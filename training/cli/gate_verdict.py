"""Release-gate verdict: which cached scores count, whether an arm passes, and whether a PASS flag
is still valid (DECISIONS 2026-12-04, 2026-12-05 (b), (e)).

The rules:

- A verdict needs exactly one valid score for each of the three approved holdouts (``GAME_IDS``).
  A score is valid when the ``model``, ``game_id`` and ``truth_set`` inside it are right, it sits
  under its canonical filename, and the inputs recorded in it equal the inputs as they are now.
  Missing, duplicate, misnamed, stale or unreadable scores give no verdict; scores for other games
  or other arms are ignored and never counted.
- Only a selectable arm (``SELECTABLE``) can pass: pooled k/n >= 0.90 over exactly the three
  validated holdouts, compared in integers (100 k >= 90 n), so 0.90 passes and 0.8999 fails.
- A PASS flag is JSON naming the arm, the per-game k/n and the input fingerprints. It is honoured
  only while it names a selectable arm and the three holdouts, its fingerprints equal the current
  inputs, and the verdict recomputed from the current scores still passes.

The pure functions (``select_scores``, ``verdict``, ``flag_payload``, ``validate_flag``) take
plain data; the I/O helpers below them compute fingerprints and are shared by the gate's runners
(``gate_run.py``, ``gate_score.py``) and by shipping-configuration scoring.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

GAME_IDS = (
    "heat__2026.05.31_vs_Spencerport_gold_2_away",
    "heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away",
    "heat__2026.07.06_vs_Chili_Vortex_away",
)
# B_selB only: A_selA is information-only until A is retrained under the current held-out list
# (its selector was trained under an older exclusion list, and round 12 forbids rebuilding it
# without a retrain; DECISIONS, round-12 block, 2026-12-06)
SELECTABLE = ("B_selB",)
PASS_NUM, PASS_DEN = 90, 100  # pooled in-frame share >= 0.90
TRUTH_TAG = "render_gate_truth"
FLAG_SCHEMA = "gate_pass/1"
FLAG_SCOPE = (
    "ACCURACY gate only. Release also needs the shipping configuration to score >= 0.90 pooled "
    "in frame on the same three holdouts (DECISIONS 2026-12-05 (e)) and Mark's side-by-side "
    "review."
)


def score_filename(model: str, game_id: str) -> str:
    return f"{model}__{game_id}.json"


def truth_set_name(game_id: str) -> str:
    return f"{game_id}__{TRUTH_TAG}"


def passes_threshold(k: int, n: int) -> bool:
    return n > 0 and PASS_DEN * k >= PASS_NUM * n


# --------------------------------------------------------------------------- pure logic


@dataclass
class GameScore:
    game_id: str
    k: int
    n: int
    name: str


@dataclass
class Selection:
    """The outcome of checking one arm's cached scores against the current inputs."""

    model: str
    valid: dict[str, GameScore] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)  # block the verdict
    stale: list[str] = field(
        default_factory=list
    )  # filenames to set aside and re-score
    ignored: list[str] = field(
        default_factory=list
    )  # other games / arms: never counted


def select_scores(
    records: list[tuple[str, dict | None]],
    model: str,
    current_inputs: dict[str, dict | None],
) -> Selection:
    """Pick ``model``'s valid score per holdout from ``records`` (filename, parsed JSON or None
    when unreadable). ``current_inputs[game_id]`` is the fingerprint the score must carry, or None
    when the inputs cannot be computed (e.g. a chain not finished or not yet bound)."""
    sel = Selection(model)
    prefix = f"{model}__"
    by_game: dict[str, list[tuple[str, dict]]] = {}
    for name, rec in sorted(records, key=lambda r: r[0]):
        claims_model = name.startswith(prefix)
        if not isinstance(rec, dict):
            if claims_model:
                sel.problems.append(f"{name}: unreadable score file")
            else:
                sel.ignored.append(f"{name}: unreadable, not this arm's name")
            continue
        inner_model, gid = rec.get("model"), rec.get("game_id")
        if inner_model != model:
            if claims_model:
                sel.problems.append(
                    f"{name}: named for {model} but holds model {inner_model!r}"
                )
            else:
                sel.ignored.append(f"{name}: model {inner_model!r}")
            continue
        if gid not in GAME_IDS:
            sel.ignored.append(f"{name}: game {gid!r} is not an approved holdout")
            continue
        by_game.setdefault(gid, []).append((name, rec))
    for gid in GAME_IDS:
        found = by_game.get(gid, [])
        if not found:
            sel.problems.append(f"{gid}: no score")
            continue
        if len(found) > 1:
            names = ", ".join(n for n, _ in found)
            sel.problems.append(f"{gid}: {len(found)} scores claim this game ({names})")
            continue
        name, rec = found[0]
        if name != score_filename(model, gid):
            sel.problems.append(
                f"{name}: holds {gid} but is not named {score_filename(model, gid)}"
            )
            continue
        if rec.get("truth_set") != truth_set_name(gid):
            sel.problems.append(
                f"{name}: truth set {rec.get('truth_set')!r}, not {truth_set_name(gid)}"
            )
            continue
        counts = rec.get("counts") or {}
        try:
            k, n = int(counts["in"]), int(rec["scored"])
            bad = n <= 0 or k < 0 or k > n or k + int(counts["out"]) != n
        except (KeyError, TypeError, ValueError):
            bad = True
        if not bad:
            # the score's counts cover exactly the validated truth frames, each once
            tr = rec.get("truth_rows") or {}
            try:
                bad = sum(int(v) for v in counts.values()) != int(tr["frames"])
            except (KeyError, TypeError, ValueError):
                bad = True
        if bad:
            sel.problems.append(
                f"{name}: malformed counts (or counts that are not one per truth frame)"
            )
            continue
        cur = current_inputs.get(gid)
        if cur is None:
            sel.problems.append(f"{name}: current inputs for {gid} are unavailable")
            continue
        other = {
            h: v.get("chain_model")
            for h, v in (cur.get("halves") or {}).items()
            if v.get("chain_model") != model
        }
        if other:
            # chains of another arm under this arm's dir (Codex round 4 (5): three B_heur
            # chains gave B_selB a PASS through the cached path)
            sel.problems.append(f"{name}: chains {other} were not run for {model}")
            continue
        if rec.get("inputs") != cur:
            sel.stale.append(name)
            sel.problems.append(f"{name}: {describe_mismatch(rec.get('inputs'), cur)}")
            continue
        sel.valid[gid] = GameScore(gid, k, n, name)
    return sel


def describe_mismatch(recorded: dict | None, current: dict) -> str:
    if recorded is None:
        return "no recorded inputs (unbound score)"
    keys = sorted(diff_keys(recorded, current))
    return "inputs changed: " + ", ".join(keys[:8]) + (" ..." if len(keys) > 8 else "")


def diff_keys(a, b, prefix: str = "") -> list[str]:
    """Dotted paths where two nested dicts differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += diff_keys(a.get(k), b.get(k), f"{prefix}{k}.")
        return out
    return [] if a == b else [prefix.rstrip(".") or "<root>"]


def verdict(sel: Selection) -> dict:
    """The verdict for one arm. ``passes`` only for a selectable arm with exactly the three
    validated holdouts, no problems, and pooled k/n >= 0.90."""
    k = sum(s.k for s in sel.valid.values())
    n = sum(s.n for s in sel.valid.values())
    complete = set(sel.valid) == set(GAME_IDS) and not sel.problems
    reasons = list(sel.problems)
    if sel.model not in SELECTABLE:
        reasons.append(f"{sel.model} is information only; it cannot pass")
    passes = sel.model in SELECTABLE and complete and passes_threshold(k, n)
    if complete and not passes_threshold(k, n):
        reasons.append(f"pooled {k}/{n} is below 0.90")
    return {
        "model": sel.model,
        "games": {g: {"k": s.k, "n": s.n} for g, s in sorted(sel.valid.items())},
        "k": k,
        "n": n,
        "complete": complete,
        "passes": passes,
        "reasons": reasons,
    }


def flag_payload(
    v: dict, inputs: dict[str, dict], scorer_sha256: str, written: str
) -> dict:
    if not v["passes"]:
        raise ValueError(f"{v['model']} does not pass; refusing to write a PASS flag")
    return {
        "schema": FLAG_SCHEMA,
        "arm": v["model"],
        "scope": FLAG_SCOPE,
        "games": v["games"],
        "pooled": {"k": v["k"], "n": v["n"]},
        "inputs": {g: inputs[g] for g in GAME_IDS},
        "scorer_sha256": scorer_sha256,
        "written": written,
    }


def validate_flag(
    text: str, current: dict, current_inputs: dict[str, dict | None]
) -> tuple[bool, str]:
    """Is a PASS flag still a valid reason to skip arm A? ``current`` is the verdict recomputed
    now for the arm the flag names; ``current_inputs`` that arm's current fingerprints."""
    try:
        f = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, "not JSON (legacy or garbage flag)"
    if not isinstance(f, dict) or f.get("schema") != FLAG_SCHEMA:
        return (
            False,
            f"schema is {f.get('schema') if isinstance(f, dict) else None!r}, not {FLAG_SCHEMA}",
        )
    arm = f.get("arm")
    if arm not in SELECTABLE:
        return False, f"arm {arm!r} is not selectable"
    if current.get("model") != arm:
        return (
            False,
            f"recomputed verdict is for {current.get('model')!r}, flag names {arm!r}",
        )
    if set(f.get("games") or {}) != set(GAME_IDS) or set(f.get("inputs") or {}) != set(
        GAME_IDS
    ):
        return False, "flag does not cover exactly the three holdouts"
    for g in GAME_IDS:
        if current_inputs.get(g) is None:
            return (
                False,
                f"{g}: current inputs unavailable (chain unfinished, unbound or stale)",
            )
        if f["inputs"][g] != current_inputs[g]:
            return False, f"{g}: " + describe_mismatch(
                f["inputs"][g], current_inputs[g]
            )
    if not current.get("passes"):
        return False, "recomputed verdict does not pass: " + "; ".join(
            current.get("reasons", [])
        )
    return True, f"{arm} passes: pooled {current['k']}/{current['n']}"


# --------------------------------------------------------------------------- I/O helpers


def sha256_file(path: str | os.PathLike) -> str:
    """sha256 of a file's bytes, read every time. No cache: a cache keyed on size and mtime let a
    same-size replacement with its mtime restored keep the old digest (round-7 review 2)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sha256_or_none(path) -> str | None:
    return sha256_file(path) if path is not None and Path(path).exists() else None


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def step_configs(zoom: float | None) -> dict:
    """The selection / planning / render settings a chain and its score depend on: the product
    defaults, with the chain's zoom override applied."""
    from video_grouper.pipeline.steps.ball_select import BallSelectStepConfig
    from video_grouper.pipeline.steps.plan_camera import PlanCameraStepConfig
    from video_grouper.pipeline.steps.render import RenderStepConfig

    select = BallSelectStepConfig().model_dump()
    select.pop("select_model_path", None)  # bound separately, by content
    plan = PlanCameraStepConfig().model_dump()
    if zoom is not None:
        plan["plan_zoom_scale"] = float(zoom)
    return {"select": select, "plan": plan, "render": RenderStepConfig().model_dump()}


CHAIN_INPUTS = "chain_inputs.json"
OUTPUTS = ("detections.json", "trajectory.json", "camera_path.json")


def chain_record(inputs: dict, wd: Path) -> dict:
    """What ``chain_inputs.json`` holds: the inputs the chain was run with, and its outputs."""
    return {"inputs": inputs, "outputs": {f: sha256_or_none(wd / f) for f in OUTPUTS}}


# EXP-BALL-79 amendment 6 (declared before any comparison): a legacy chain bound by evidence +
# resample keeps that record beside its inputs and outputs
BIND_KEYS = ("bound_by", "evidence")
RESAMPLE_N, RESAMPLE_SEED = 50, 20261206
RESAMPLE_TOL = {"xy_px": 0.5, "size_px": 0.5, "score": 1e-3}


def frame_key_problems(frames, n_frames: int) -> list[str]:
    """Why a detections.json ``frames`` map cannot be resampled: it must be a non-empty map
    whose keys are canonical frame numbers ("12", never "012" or "12.0"), each inside the clip,
    with at least RESAMPLE_N of them (round-6 review: an empty map bound on zero frames, and
    "0"/"00" both read as frame 0)."""
    if not isinstance(frames, dict):
        return ["detections hold no frames map"]
    bad = [
        k
        for k in frames
        if not (isinstance(k, str) and k.isdigit() and k == str(int(k)))
    ]
    if bad:
        return [f"frame keys not canonical: {bad[:3]}"]
    out = [k for k in frames if not 0 <= int(k) < n_frames]
    if out:
        return [f"frame keys outside the clip: {out[:3]}"]
    if len(frames) < RESAMPLE_N:
        return [
            f"{len(frames)} detected frames, fewer than the {RESAMPLE_N} to resample"
        ]
    import math  # noqa: PLC0415

    for k, rows in frames.items():
        try:
            ok = isinstance(rows, list) and all(
                len(r) >= 3 and all(math.isfinite(float(v)) for v in r) for r in rows
            )
        except (TypeError, ValueError):
            ok = False
        if not ok:  # every row, not only the sampled ones (round-7 review)
            return [f"frame {k}: a row that is not finite numbers"]
    return []


def resample_frames(keys) -> list[int]:
    """Amendment 6's frames: 50 of the half's sampled frame keys, numpy default_rng(20261206)."""
    import numpy as np  # noqa: PLC0415

    ks = sorted(int(k) for k in keys)
    rng = np.random.default_rng(RESAMPLE_SEED)
    return sorted(
        int(g) for g in rng.choice(ks, min(RESAMPLE_N, len(ks)), replace=False)
    )


def compare_resample(stored, fresh, floor: float, top_k: int) -> tuple[bool, dict]:
    """One frame's stored rows against re-detected rows ((x, y, score, size) each), amendment
    6's tolerance: equal counts, rows paired after sorting by (score, x), each within 0.5 px
    and 1e-3 in score. A count may differ only by rows whose score is within 1e-3 of the floor
    or of the top-k cut. Returns (ok, max differences)."""
    tol = RESAMPLE_TOL["score"]
    import math  # noqa: PLC0415

    for r in [*stored, *fresh]:
        try:
            ok = len(r) >= 3 and all(math.isfinite(float(v)) for v in r)
        except (TypeError, ValueError):
            ok = False
        if not ok:  # NaN compares false with everything, so it would pass any tolerance
            return False, {"row": repr(r)[:80]}

    def key(r):
        return (-float(r[2]), float(r[0]))

    a, b = sorted(stored, key=key), sorted(fresh, key=key)
    if len(a) != len(b):
        long_, short = (a, b) if len(a) > len(b) else (b, a)
        cut = float(short[-1][2]) if len(short) >= top_k else None
        extra = long_[len(short) :]
        if not all(
            abs(float(r[2]) - floor) <= tol
            or (cut is not None and abs(float(r[2]) - cut) <= tol)
            for r in extra
        ):
            return False, {"count": (len(a), len(b))}
        a, b = a[: len(short)], b[: len(short)]
    d = {"xy_px": 0.0, "size_px": 0.0, "score": 0.0}
    for r, s in zip(a, b, strict=True):
        d["xy_px"] = max(
            d["xy_px"], abs(float(r[0]) - float(s[0])), abs(float(r[1]) - float(s[1]))
        )
        d["score"] = max(d["score"], abs(float(r[2]) - float(s[2])))
        if len(r) > 3 and len(s) > 3:
            d["size_px"] = max(d["size_px"], abs(float(r[3]) - float(s[3])))
    return all(d[k] <= RESAMPLE_TOL[k] for k in d), d


def check_chain(wd: Path, inputs: dict) -> tuple[str, list[str]]:
    """Verify a finished chain dir before reusing it. Returns ("ok" | "adopt" | "mismatch",
        differing keys). "adopt" = a chain without chain_inputs.json: the caller refuses it (exit 3);
    only `gate_run.py bind-legacy` writes a record for one. A bound record's ``bound_by`` and
    ``evidence`` are kept beside inputs and outputs and not compared."""
    p = wd / CHAIN_INPUTS
    if not p.exists():
        return "adopt", []
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec = {k: v for k, v in rec.items() if k not in BIND_KEYS}
    keys = diff_keys(rec, chain_record(inputs, wd))
    return ("ok" if not keys else "mismatch"), keys


def write_chain_record(wd: Path, inputs: dict) -> None:
    tmp = wd / (CHAIN_INPUTS + ".tmp")
    tmp.write_text(json.dumps(chain_record(inputs, wd), indent=1, sort_keys=True))
    os.replace(tmp, wd / CHAIN_INPUTS)


def _exclusions_sha256() -> str:
    from training.data_prep import reference_label_dataset as dd  # noqa: PLC0415

    return dd.default_exclusions().sha256


HALVES = ("h1", "h2")  # a gate game is scored on both halves, named, never globbed


def half_dirs(chain_root: Path, model: str, game_id: str) -> list[Path]:
    """The two chain dirs a game's score needs, by name."""
    return [Path(chain_root) / model / f"{game_id}__{h}" for h in HALVES]


def score_inputs(
    truth_dir: Path,
    wds: list[Path],
    game_dir: str | Path | None = None,
    clips_root: Path | None = None,
    rehash_clips: bool = False,
) -> dict | None:
    """The fingerprint a game's score is bound to, recomputed from disk; None when any half is
    unfinished or unbound (no chain_inputs.json yet), when ``wds`` are not the game's two named
    halves, or when the truth manifest's game is not ``game_dir`` (the game the score reads).

    With ``clips_root`` each half's clip record there must be the bytes its chain recorded,
    and the chain dir's copy must say the same; with ``rehash_clips`` the clip video is hashed
    too and must be the chain's (round-7 review 3; the PASS recheck before A asks for it,
    the scorer's ten-minute loop does not)."""
    try:
        manifest = json.loads((truth_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    gid = manifest.get("game_id")
    # exactly the two named halves of the truth's game (round-7 review: a glob let one half,
    # or none, stand for the game)
    if sorted(Path(w).name for w in wds) != [f"{gid}__{h}" for h in HALVES]:
        return None
    # the game.json that scoring reads, and the truth set made from that same game dir
    # (round-7 review (4): the fingerprint followed the manifest while scoring read the
    # configured dir)
    if game_dir is not None:
        clip = manifest.get("clip")
        if not clip or Path(clip).resolve() != Path(game_dir).resolve():
            return None
    read_from = game_dir if game_dir is not None else manifest.get("clip")
    halves = {}
    for wd in wds:
        if not (wd / "camera_path.json").exists() or not (wd / CHAIN_INPUTS).exists():
            return None
        rec = json.loads((wd / CHAIN_INPUTS).read_text(encoding="utf-8"))
        ci = rec.get("inputs", {})
        # The chain's outputs and selector must still be what it was run with; otherwise the
        # chain itself is stale and no score can be bound to it until gate_run re-runs it.
        if rec.get("outputs") != {f: sha256_or_none(wd / f) for f in OUTPUTS}:
            return None
        if ci.get("selector_sha256") != sha256_or_none(ci.get("selector_path")):
            return None
        # a chain given a frozen copy of a published file is current only while the published
        # file still holds those bytes: a selector or score map replaced after the chain makes
        # it (and every score and PASS flag over it) stale (Codex round 4 (2))
        for src_key, sha_key in (
            ("selector_source", "selector_sha256"),
            ("score_map_source", "score_map_sha256"),
        ):
            if ci.get(src_key) and sha256_or_none(ci[src_key]) != ci.get(sha_key):
                return None
        # a published selector is current only while its publication record still names its
        # bytes AND the exclusion list in force: a selector trained before a list change is
        # stale, and a rescore must not reissue a PASS over it (round-6 review (5))
        pub = None
        # a release arm's chain must name its published selector (round-7 review (5): a record
        # without selector_source skipped this check); an information arm such as B_cal
        # re-selects with v7, which is no publication of ours
        if ci.get("model") in SELECTABLE and not ci.get("selector_source"):
            return None
        if ci.get("selector_source") and ci.get("model") in SELECTABLE:
            pub_p = Path(ci["selector_source"]).with_suffix(".complete.json")
            try:
                pub = json.loads(pub_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if (
                pub.get("selector_sha256") != ci.get("selector_sha256")
                or pub.get("excluded_targets_sha256") != _exclusions_sha256()
            ):
                return None
        if clips_root is not None:
            # the clip the chain ran on is still the clip the gate defines for this half
            try:
                mb = (Path(clips_root) / f"{wd.name}.json").read_bytes()
                same = json.loads(mb) == json.loads(
                    (wd / "gate_clip.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                return None
            if hashlib.sha256(mb).hexdigest() != ci.get("gate_clip_sha256") or not same:
                return None
            if rehash_clips:
                mp4 = Path(clips_root) / f"{wd.name}.mp4"
                clip_rec = ci.get("clip") or {}
                if clip_rec.get("name") != mp4.name or (
                    sha256_or_none(mp4) != clip_rec.get("sha256")
                ):
                    return None
        det = json.loads((wd / "detections.json").read_text(encoding="utf-8"))
        halves[wd.name] = {
            # the clip video the chain recorded (rehashed only on the PASS recheck)
            "clip_sha256": (ci.get("clip") or {}).get("sha256"),
            # the arm the chain was run for, read from inside its record: a score names
            # its model, and a chain of another arm must not stand for it (round 3 #4)
            "chain_model": ci.get("model"),
            # the clip record whose offset maps each truth frame to the chain's frames
            "gate_clip_sha256": sha256_or_none(wd / "gate_clip.json"),
            "chain_inputs_sha256": sha256_file(wd / CHAIN_INPUTS),
            "detections_sha256": sha256_file(wd / "detections.json"),
            "detector_model": det.get("model"),
            "detector_onnx_sha256": ci.get("detector_onnx_sha256"),
            "selector_sha256": sha256_or_none(ci.get("selector_path")),
            "selector_source": ci.get("selector_source"),
            "selector_publication_sha256": (
                sha256_file(Path(ci["selector_source"]).with_suffix(".complete.json"))
                if pub is not None
                else None
            ),
            "score_map_source": ci.get("score_map_source"),
            "camera_path_sha256": sha256_file(wd / "camera_path.json"),
            # "evidence+resample" for a legacy chain bound under amendment 6, else None
            "bound_by": rec.get("bound_by"),
            "configs": step_configs(ci.get("zoom")),
        }
    if not halves:
        return None
    return {
        "truth_set": truth_dir.name,
        "truth_manifest_sha256": sha256_file(truth_dir / "manifest.json"),
        # the game's own record (halves, field polygon, segments) the truth and chains rest on
        # (the game dir scoring reads; checked above to be the truth set's own)
        "game_json_sha256": (
            sha256_or_none(Path(read_from) / "game.json") if read_from else None
        ),
        "labels_sha256": sha256_or_none(truth_dir / "labels.json"),
        # the code that turns labels into counts: a score from an older render_gate (which
        # counted a repeated truth row twice) is stale, set aside and re-scored
        "render_gate_sha256": sha256_file(Path(__file__).with_name("render_gate.py")),
        # the exclusion list in force: a list change makes every score and PASS stale
        "excluded_targets_sha256": _exclusions_sha256(),
        "halves": halves,
    }


def read_scores(scores_dir: Path) -> list[tuple[str, dict | None]]:
    """Every *.json directly in ``scores_dir`` (not stale/), parsed, or None if unreadable."""
    out = []
    for p in sorted(scores_dir.glob("*.json")):
        try:
            out.append((p.name, json.loads(p.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            out.append((p.name, None))
    return out


def evaluate(model: str, scores_dir: Path, inputs_for) -> tuple[Selection, dict, dict]:
    """(selection, verdict, current inputs) for ``model``; ``inputs_for(model, game_id)`` returns
    the current fingerprint or None."""
    cur = {g: inputs_for(model, g) for g in GAME_IDS}
    sel = select_scores(read_scores(scores_dir), model, cur)
    return sel, verdict(sel), cur


def check_flag_file(path: Path, scores_dir: Path, inputs_for) -> tuple[bool, str]:
    """Re-validate a PASS_* flag file against the current scores and inputs."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return False, f"unreadable: {e}"
    try:
        arm = json.loads(text).get("arm")
    except (ValueError, AttributeError):
        arm = None
    if path.name != f"PASS_{arm}":
        return (
            False,
            f"file name {path.name} does not match its arm {arm!r} (only PASS_<arm> counts)",
        )
    if arm not in SELECTABLE:
        return validate_flag(text, {"model": arm}, {})
    _, v, cur = evaluate(arm, scores_dir, inputs_for)
    return validate_flag(text, v, cur)


def gate_inputs_for(
    chain_root: Path,
    clips_root: Path,
    truth_root: Path,
    game_dirs: dict[str, str],
    rehash_clips: bool = False,
):
    """``inputs_for(model, game_id)`` over the gate's layout: the two named halves'
    chains ``chain_root/<model>/<game_id>__h1|h2`` (both clips must exist, their clip records
    the ones the chains recorded; ``rehash_clips`` also hashes the videos), truth sets
    ``truth_root/<game_id>__render_gate_truth``, and the game dir scoring reads."""

    def inputs_for(model: str, game_id: str) -> dict | None:
        if game_id not in game_dirs:
            return None
        if not all((clips_root / f"{game_id}__{h}.mp4").exists() for h in HALVES):
            return None
        truth = truth_root / truth_set_name(game_id)
        if not (truth / "manifest.json").exists():
            return None
        return score_inputs(
            truth,
            half_dirs(chain_root, model, game_id),
            game_dirs[game_id],
            clips_root,
            rehash_clips,
        )

    return inputs_for
