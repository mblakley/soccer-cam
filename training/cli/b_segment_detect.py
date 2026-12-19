"""Run detector B over one half of a game, segment by segment, on game.json's global frame axis.

Production runs number frames on their own combined video, which need not match ``game.json``'s
segments (NY Rush 2025.05.17 and Buffalo Empire 2024.06.15 did not), so their labels cannot be
placed on decoded frames. This runs the product's own B detection
(``video_grouper.pipeline.steps.ball_detect._run_detection_with_session`` with
``BallDetectStepConfig``'s defaults: tiling, thresholds, top-K, box format) on each segment clip of
the half, with the sample phase chosen so the sampled frames are ``global % stride == 0``, and
writes the half in the layout ``training.data_prep.near_mid_dataset`` reads as a half run:

    <out>/<game_id>__h<n>/detections.json     candidates/2, frames keyed by GLOBAL frame
    <out>/<game_id>__h<n>/field_polygon.json  the game.json polygon the detector used
    <out>/<game_id>__h<n>/produced_on.json    game, game.json sha256, segments + sha256s, grid
                                              {g_offset: 0, stride, n_frames, play}, model, timing

Guards: the model file must match ``--model-sha256``; the game must not be rotated (``game.json``
``video_rotation``: the product's decoder refuses a display-rotation tag rather than ignore it, and
this keeps that rule); every segment must decode to exactly ``game.json``'s frame count, or the run
stops (the frame axis is the point of this tool); the one exception is a segment whose last packet
alone is flagged discard, which decodes one short with every other index unchanged; a half already written is refused. Each finished
segment is kept as ``seg_<name>.json`` so a stopped run resumes where it left off (removed once the
half is written); ``--max-segments`` (timing) writes under ``<out>/_partial``. Segments are
copied to a local work directory before decoding and deleted after.

With ``--near-model`` and ``--person-model`` (each pinned by sha256) the same pass also runs the
product's evidence detectors, as a production run configured with ``near_model_path`` and
``person_model_path`` does (``_SampledEvidence``: ``NearBallDetector`` on ``NearCanvas.for_game``,
the tiled person detector, and ``route_hybrid_rows``). The half's ``detections.json`` then also
holds, keyed by the same global frames:

    frames            B's rows (x, y, score, size): the twelve best per sample, the B rows a
                      production run with Near evidence keeps (``raw_candidate_frames`` source 0)
    near_frames       Near's rows (x, y, score) in source pixels (source 1)
    routed_frames     the product's routed rows (x, y, score, size, source)
    people            person boxes (x1, y1, x2, y2, ...) per sample

``people_pts`` / ``time_base`` are left out: they are each segment's own clock.

Differences from a production run: no motion analysis, and one detector session per half instead
of per game.

    python -m training.cli.b_segment_detect --registry F:/training_data/game_registry.json \\
      --game heat__2026.05.28_vs_Fairport_away --half 1 --model B.onnx --model-sha256 <sha> \\
      --stride 16 --out G:/.../bhalves --work G:/.../work [--max-segments 1] \\
      [--near-model near.onnx --near-sha256 <sha> --person-model person.onnx --person-sha256 <sha>]
"""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import active_play_ranges


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024**2):
            h.update(chunk)
    return h.hexdigest()


def game_home(registry: Path, game_id: str) -> Path:
    entries = json.loads(registry.read_bytes())
    match = [e for e in entries if e.get("game_id") == game_id]
    if len(match) != 1:
        raise SystemExit(f"{game_id}: {len(match)} registry entries")
    p = Path(match[0]["path"])
    return p if p.is_dir() else p.parent


def half_range(meta: dict, half: int) -> tuple[int, int]:
    """Global ``(lo, hi)`` (inclusive) of ``first_half`` / ``second_half`` in ``game_state``."""
    phase = ("first_half", "second_half")[half - 1]
    states = [p for p in meta.get("game_state") or [] if p.get("phase") == phase]
    if len(states) != 1:
        raise SystemExit(f"game.json has {len(states)} {phase} entries, not 1")
    ranges = active_play_ranges(meta["segments"], states)
    if len(ranges) != 1:
        raise SystemExit(f"game.json's {phase} does not resolve to its segments")
    return ranges[0]


def sample_phase(global_offset: int, stride: int) -> int:
    """The local sample phase that puts the samples of a segment at ``global % stride == 0``."""
    return (-global_offset) % stride


def segments_of(meta: dict, lo: int, hi: int) -> list[dict]:
    return [
        s
        for s in sorted(meta["segments"], key=lambda z: int(z["global_offset"]))
        if int(s["global_offset"]) <= hi
        and int(s["global_offset"]) + int(s["frames"]) > lo
    ]


def tail_discarded(packets: list[tuple[int, bool]], frames: int) -> bool:
    """True when ``(pts, discard)`` packets hold ``frames`` frames and only the last in
    presentation order is flagged discard: the decoder drops it and every other index stands."""
    if len(packets) != frames:
        return False
    flags = [discard for _, discard in sorted(packets)]
    return flags[-1] and not any(flags[:-1])


def clip_packets(clip: Path) -> list[tuple[int, bool]]:
    import av  # noqa: PLC0415

    with av.open(str(clip)) as c:
        return [
            (p.pts, bool(p.is_discard))
            for p in c.demux(c.streams.video[0])
            if p.pts is not None
        ]


def to_global(frames: dict, global_offset: int, lo: int, hi: int) -> dict[str, list]:
    """Segment-local candidate rows keyed by global frame, kept inside ``[lo, hi]``."""
    out = {}
    for k, rows in frames.items():
        g = int(k) + global_offset
        if lo <= g <= hi:
            out[str(g)] = rows
    return out


def split_evidence(art: dict, off: int, lo: int, hi: int) -> dict[str, dict]:
    """One segment's production artifact with Near and person evidence, keyed by global frame
    inside ``[lo, hi]``: B rows and Near rows from ``raw_candidate_frames`` (source 0 / 1), the
    product's routed rows, and person boxes. Every sample must carry both sources' rows list and
    a person list, or the run stops."""
    raw = art.get("raw_candidate_frames")
    people = art.get("people")
    if raw is None or people is None or art.get("candidate_sources") != ["B", "Near"]:
        raise SystemExit(
            "evidence requested but the artifact has no Near or person rows"
        )
    if set(raw) != set(art["frames"]) or {str(k) for k in people} != set(art["frames"]):
        raise SystemExit("evidence rows do not cover the same samples as B")
    b, near = {}, {}
    for k, rows in raw.items():
        b[k] = [list(r[:4]) for r in rows if r[-1] == 0]
        near[k] = [list(r[:3]) for r in rows if r[-1] == 1]
        if len(b[k]) + len(near[k]) != len(rows):
            raise SystemExit(f"sample {k}: rows with an unknown source")
    return {
        "frames": to_global(b, off, lo, hi),
        "near_frames": to_global(near, off, lo, hi),
        "routed_frames": to_global(art["frames"], off, lo, hi),
        "people": to_global({str(k): v for k, v in people.items()}, off, lo, hi),
    }


EVIDENCE_KEYS = ("near_frames", "routed_frames", "people")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", required=True)
    ap.add_argument("--game", required=True)
    ap.add_argument("--half", type=int, choices=(1, 2), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-sha256", required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument(
        "--max-segments", type=int, default=0, help="timing runs: stop after N segments"
    )
    ap.add_argument(
        "--near-model", help="the product's Near detector (with --person-model)"
    )
    ap.add_argument("--near-sha256")
    ap.add_argument("--person-model", help="the product's person detector")
    ap.add_argument("--person-sha256")
    a = ap.parse_args(argv)
    for flag in ("out", "work"):
        if str(getattr(a, flag)).upper().startswith("C:"):
            raise SystemExit(f"--{flag} must not be on C:")

    from video_grouper.inference.model_runtime import open_model  # noqa: PLC0415
    from video_grouper.pipeline.steps.ball_detect import (  # noqa: PLC0415
        BallDetectStepConfig,
        _run_detection_with_session,
    )

    model = Path(a.model).resolve()
    if model.name != "B.onnx":
        raise SystemExit(
            "the model file must be named B.onnx (the half-run reader checks it)"
        )
    model_sha = sha256_file(model)
    if model_sha != a.model_sha256:
        raise SystemExit(f"model sha256 {model_sha} is not the pinned {a.model_sha256}")
    evidence: dict[str, Path] = {}
    if a.near_model or a.person_model:
        if not (a.near_model and a.person_model):
            raise SystemExit("--near-model and --person-model go together")
        for role, path, pinned in (
            ("near", a.near_model, a.near_sha256),
            ("person", a.person_model, a.person_sha256),
        ):
            evidence[role] = Path(path).resolve()
            got = sha256_file(evidence[role])
            if got != pinned:
                raise SystemExit(
                    f"{role} model sha256 {got} is not the pinned {pinned}"
                )
    evidence_sha = {role: sha256_file(p) for role, p in evidence.items()}
    home = game_home(Path(a.registry), a.game)
    gj = home / "game.json"
    meta = json.loads(gj.read_bytes())
    if int(meta.get("video_rotation") or 0) != 0:
        raise SystemExit(
            f"{a.game} is rotated ({meta['video_rotation']}): the product decoder refuses it"
        )
    polygon = np.asarray(meta["field_polygon"], dtype=np.float64)
    lo, hi = half_range(meta, a.half)
    segs = segments_of(meta, lo, hi)
    if a.max_segments:
        segs = segs[: a.max_segments]
    # A timing run is never left where the dataset builder looks for complete halves.
    dst = Path(a.out) / ("_partial" if a.max_segments else "") / f"{a.game}__h{a.half}"
    if (dst / "produced_on.json").exists():
        raise SystemExit(f"{dst} already holds a written half")
    dst.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    use_gpu = a.device.startswith(("cuda", "gpu"))
    session = open_model(model, use_gpu)
    model_info: dict = {"source": "path", "path": str(model), "sha256": model_sha}
    if evidence:
        model_info["evidence_sha256"] = evidence_sha

    frames: dict[str, list] = {}
    extra: dict[str, dict] = {k: {} for k in EVIDENCE_KEYS} if evidence else {}
    evidence_facts: dict = {}
    seg_receipts, fps, size = [], None, None
    started = time.monotonic()
    print(
        f"{a.game} h{a.half}: frames {lo}-{hi}, {len(segs)} segments, stride {a.stride}",
        flush=True,
    )
    resume_key = {
        "model_sha256": model_sha,
        "stride": a.stride,
        "play": [lo, hi],
        "evidence_sha256": evidence_sha,
    }
    for s in segs:
        off, n = int(s["global_offset"]), int(s["frames"])
        raw = home / f"{s['seg']}.mp4"
        t0 = time.monotonic()
        done = dst / f"seg_{s['seg']}.json"
        if done.exists():
            seg = json.loads(done.read_bytes())
            if seg["key"] == resume_key and seg["receipt"]["global_offset"] == off:
                frames.update(seg["frames"])
                for key in extra:
                    extra[key].update(seg[key])
                evidence_facts = evidence_facts or seg.get("evidence_facts", {})
                fps = fps or seg["fps"]
                if size not in (None, tuple(seg["size"])):
                    raise SystemExit(
                        f"{s['seg']}: frame size differs from earlier segments"
                    )
                size = tuple(seg["size"])
                seg_receipts.append(seg["receipt"])
                print(f"  {s['seg']}: reused its finished detections", flush=True)
                continue
        with tempfile.TemporaryDirectory(prefix="bseg-", dir=work) as tmp:
            clip = Path(tmp) / raw.name
            shutil.copy2(raw, clip)
            digest = sha256_file(clip)
            if clip.stat().st_size != raw.stat().st_size:
                raise OSError(f"incomplete copy of {raw}")
            cfg = BallDetectStepConfig(
                model_path=str(model),
                device=a.device,
                detect_frame_interval=a.stride,
                detect_frame_phase=sample_phase(off, a.stride),
                near_model_path=str(evidence["near"]) if evidence else None,
                person_model_path=str(evidence["person"]) if evidence else None,
            )
            out_json = Path(tmp) / "detections.json"
            _run_detection_with_session(
                str(clip),
                str(out_json),
                session,
                polygon,
                cfg,
                dict(model_info),
                use_gpu,
            )
            art = json.loads(out_json.read_bytes())
            got = int(art["n_frames"])
            short_tail = got == n - 1 and tail_discarded(clip_packets(clip), n)
        if got != n and not short_tail:
            raise SystemExit(
                f"{s['seg']}: decoded {art['n_frames']} frames, game.json says {n}: frame axis off"
            )
        bad = [k for k in art["frames"] if (int(k) + off) % a.stride]
        if bad:
            raise SystemExit(f"{s['seg']}: samples off the global grid, e.g. {bad[:3]}")
        if size not in (None, (art["src_w"], art["src_h"])):
            raise SystemExit(f"{s['seg']}: frame size differs from earlier segments")
        size = (art["src_w"], art["src_h"])
        fps = fps or art["fps"]
        if evidence:
            parts = split_evidence(art, off, lo, hi)
            here = parts.pop("frames")
            facts = {
                k: art[k]
                for k in (
                    "canvas",
                    "near_checkpoint_sha256",
                    "candidate_sources",
                    "candidate_source_sha256",
                    "observation_profile",
                    "person_tiles",
                )
                if k in art
            }
            if evidence_facts and facts != evidence_facts:
                raise SystemExit(
                    f"{s['seg']}: evidence settings differ between segments"
                )
            evidence_facts = facts
        else:
            parts = {}
            here = to_global(art["frames"], off, lo, hi)
        receipt = {"seg": s["seg"], "global_offset": off, "frames": n, "sha256": digest}
        if short_tail:
            receipt["tail_discarded"] = True
            print(
                f"  {s['seg']}: last frame is flagged discard, not decoded", flush=True
            )
        tmp_done = done.with_suffix(".tmp")
        tmp_done.write_text(
            json.dumps(
                {
                    "key": resume_key,
                    "receipt": receipt,
                    "fps": fps,
                    "size": size,
                    "frames": here,
                    **parts,
                    "evidence_facts": evidence_facts,
                }
            )
        )
        tmp_done.replace(done)
        frames.update(here)
        for key in extra:
            extra[key].update(parts[key])
        seg_receipts.append(receipt)
        print(
            f"  {s['seg']}: {len(art['frames'])} samples in {time.monotonic() - t0:.0f} s",
            flush=True,
        )
    total = sum(int(s["frames"]) for s in meta["segments"])
    detections = {
        "schema": "candidates/2",
        "stride": a.stride,
        "src_w": size[0],
        "src_h": size[1],
        "fps": fps,
        "n_frames": total,
        "frames": dict(sorted(frames.items(), key=lambda kv: int(kv[0]))),
        "model": model_info,
    }
    for key, rows in extra.items():
        detections[key] = dict(sorted(rows.items(), key=lambda kv: int(kv[0])))
    detections.update(evidence_facts)
    produced = {
        "game": a.game,
        "game_json_sha256": sha256_file(gj),
        "video_rotation": 0,
        "segments": seg_receipts,
        "grid": {
            "rule": f"global frames with index % {a.stride} == 0, game.json's axis",
            "stride": a.stride,
            "g_offset": 0,
            "n_frames": total,
            "play": [lo, hi],
        },
        "model_sha256": model_sha,
        "evidence_sha256": evidence_sha,
        "detector_config": "BallDetectStepConfig defaults (production)"
        + (", with Near and person evidence" if evidence else ""),
        "device": a.device,
        "seconds": round(time.monotonic() - started, 1),
        "partial": bool(a.max_segments),
    }
    for name, value in (
        ("field_polygon.json", {"polygon": polygon.tolist()}),
        ("detections.json", detections),
        ("produced_on.json", produced),
    ):
        tmp = dst / (name + ".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(dst / name)
    for s in segs:
        (dst / f"seg_{s['seg']}.json").unlink(missing_ok=True)
    print(
        f"done: {len(frames)} samples in {produced['seconds']} s -> {dst}", flush=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
