"""v4 ball detector — heatmap + multi-frame training entry.

Assembles training games from the far-label sets (the human far-ball
corrections + trusted reference near/mid detections), renders dewarped +
polygon-masked 3-frame crops with Gaussian center targets
(:mod:`training.data_prep.heatmap_dataset`), trains the compact U-Net
(:class:`training.models.heatmap_net.HeatmapNet`), and evaluates **center
distance** (the metric AutoCam was scored on: a hit = predicted peak within
``R`` px of the labelled ball — no IoU).

Train on the 05-27 sets; hold out the Irondequoit clip for eval vs AutoCam's
74% far-recall. Run:

    python -m training.train_v4_heatmap --out G:/v4bench/hm_ds --epochs 40
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from training.data_prep import reference_label_dataset as dd
from training.data_prep.heatmap_dataset import HeatmapCropDataset

# 05-27 sets share the (human-corrected) autocam-keypoint polygon; Irondequoit
# has its own. Override via --polygon-* if these move.
DEFAULT_POLY_0527 = "D:/detect_work/field_polygon_autocam.json"
DEFAULT_POLY_IRON = "D:/detect_work/v4_test_clips/irondequoit_field_polygon.json"

# The held-out games (the gate's three, Irondequoit 06.15) are NEVER allowed into training:
# assemble_games skips them by the canonical ID in the game.json beside each set's clip
# (reference_label_dataset.HELD_OUT_GAMES), never by a token in a set or clip name.

# Per-far-label-set field polygons keyed by a token in the set's dir name. A set
# whose name contains one of these keys uses the mapped human-verified polygon;
# anything else falls back to DEFAULT_POLY_0527. This is the generic "wire a new
# game in as a training set" hook — add a (token, polygon_path) pair to onboard a
# game. (6/15 Irondequoit is held out by its game ID before this map is consulted.)
SET_POLYGONS = {
    "irondequoit": DEFAULT_POLY_IRON,
}


def _ball_labels(
    labels_path: Path,
    excl: dd.TargetExclusions | None = None,
    manifest: dict | None = None,
    read=None,
) -> dict[int, tuple[float, float]]:
    """``read``: a build's store_versions.ReadOnce reader (the bytes it hashed)."""
    if not labels_path.exists():
        return {}
    out = {}
    raw = read(labels_path) if read is not None else labels_path.read_bytes()
    clicks = json.loads(raw.decode("utf-8"))
    if excl is not None:
        # a set's clicks bypass load_human_labels: drop listed clicks saved here too; the set's
        # identity comes from its manifest
        name, game_id = excl.set_identity(labels_path.parent, manifest or {}, read)
        clicks = excl.filter_set_clicks(
            name, game_id, clicks, dd.set_frame_map(manifest or {}, read)
        )
    for label in clicks:
        # only a person's click is a positive (round 13): a model's or reference tool's
        # positioned row never becomes a CLEAN target, whoever calls this
        if label.get("source") != "human":
            continue
        if label.get("action") == "ball" and label.get("x") is not None:
            out[int(label["frame_idx"])] = (float(label["x"]), float(label["y"]))
    return out


def _set_polygon(name: str, read=None) -> list:
    """A set's field polygon. ``read``: the build's ReadOnce reader, so the polygon parsed is
    the bytes the store's input record hashed (a file swapped after hashing is refused)."""
    n = name.lower()
    path = next((p for key, p in SET_POLYGONS.items() if key in n), DEFAULT_POLY_0527)
    raw = read(Path(path)) if read is not None else Path(path).read_bytes()
    return json.loads(raw.decode("utf-8"))["polygon"]


def store_record_digest(rec: dict) -> str:
    """A verified store's identity: sha256 of its completion record (index and crop digests,
    build inputs, exclusion record), canonical JSON."""
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()


def require_resumable(ck, what, store_digest: str) -> None:
    """A warm start only from this trainer's own CLEAN checkpoint, trained under the current
    exclusion list ON THE STORE THIS RUN TRAINS ON (``store_digest``: the verified store's
    record, whose inputs this run has just re-checked): a checkpoint from other data, or from
    this store before a verdict was corrected (a new store), is refused."""
    if not isinstance(ck, dict) or ck.get("lineage") != dd.CLEAN:
        raise SystemExit(
            f"--resume {what}: not a {dd.CLEAN} checkpoint of this trainer (lineage "
            f"{ck.get('lineage') if isinstance(ck, dict) else None!r}); refusing to "
            "warm-start from it"
        )
    dd.require_exclusion_record(
        ck.get("excluded_targets"), f"--resume checkpoint {what}"
    )
    dd.require_held_out_record(
        ck.get("held_out_games_sha256"), f"--resume checkpoint {what}"
    )
    if ck.get("store_record_sha256") != store_digest:
        raise SystemExit(
            f"--resume {what}: trained on store record {ck.get('store_record_sha256')!r}, "
            f"not this run's ({store_digest}); refusing to warm-start from other data"
        )


def far_label_inputs_by_set(set_dirs, required: bool = False, blobs=None) -> dict:
    """Every file a far-label store build reads, by identity (store_versions.file_inputs),
    grouped: ``""`` the field polygons and the two committed lists, and per set directory its
    labels.json and manifest.json (the manifest read once: the bytes hashed are the bytes
    parsed for its clip), its clip, the game.json beside it and the per-segment clips that
    lists (store_versions.clip_input_paths). ``required``: a set without its manifest or labels
    is an error (a set the build used cannot drop out of the comparison). ``blobs``: a
    store_versions.ReadOnce that keeps the bytes hashed, for the build to parse (sealed
    after this, it is all the build may read)."""
    from training.data_prep import store_versions as sv  # noqa: PLC0415

    common = [
        dd.EXCLUDED_TARGETS_PATH,
        dd.IDENTITY_LESS_SETS_PATH,
        Path(DEFAULT_POLY_0527),
        *map(Path, SET_POLYGONS.values()),
    ]
    blobs = blobs if blobs is not None else sv.ReadOnce()
    # through the build's reader: the polygons are parsed from these hashed bytes after the
    # seal (_set_polygon), so they must be in it (round 13)
    present = [p for p in common if p.is_file()]
    for p in present:
        blobs.read(p)
    out = {"": sv.file_inputs(present, blobs=blobs)}
    for d in map(Path, set_dirs):
        man, lab = d / "manifest.json", d / "labels.json"
        if not (man.is_file() and lab.is_file()):
            if required:
                raise SystemExit(
                    f"{d}: a set the build used has no manifest.json or labels.json"
                )
            if not man.is_file():
                continue
        mb = blobs.read(man)
        paths = [man]
        if lab.is_file():
            blobs.read(lab)
            paths.append(lab)
        paths += sv.clip_input_paths(json.loads(mb).get("clip"), blobs)
        out[str(d)] = sv.file_inputs(paths, blobs=blobs)
    return out


def far_label_inputs(set_dirs) -> dict:
    """:func:`far_label_inputs_by_set`, flattened: the inputs record a store keeps."""
    flat: dict = {}
    for group in far_label_inputs_by_set(set_dirs).values():
        flat.update(group)
    return dict(sorted(flat.items()))


def far_label_set_dirs(root, include_sets=None) -> list[Path]:
    """The set directories a build may read under ``root`` (``include_sets``: by name)."""
    if not root:
        return []
    want = set(include_sets) if include_sets else None
    return [
        d
        for d in sorted(Path(root).iterdir())
        if (d / "manifest.json").is_file() and (want is None or d.name in want)
    ]


def assemble_games(
    far_label_dir: str,
    include_sets: list[str] | None = None,
    excl: dd.TargetExclusions | None = None,
    left_out: dict | None = None,
    identity_less: dict | None = None,
    blobs=None,
) -> list[dict]:
    """Build game specs from the far-label sets.

    Each set directory becomes a training game: its human ``labels.json`` ball
    clicks (global frame_idx on the set's raw ``clip``) are the labels, and the
    set's field polygon comes from :data:`SET_POLYGONS`. ``include_sets`` (set-dir
    names) restricts to those sets; ``None`` = every set with labels. The held-out
    Spencerport eval is ALWAYS excluded from training (hard assert) — it is the GT.
    The exclusion list applies to every set's clicks (``excl``; pass one to record it).
    A set whose game cannot be resolved (no game.json beside its clip) is left out whole and
    named in ``left_out`` when it is one of the pinned identity-less sets (``identity_less``,
    dd.identity_less_sets()); any other such set hard-fails. ``blobs``: the sealed
    store_versions.ReadOnce of the pre-build hash: every manifest, labels.json and game.json
    is parsed from the bytes hashed (a file not hashed before refuses).
    """
    from training.data_prep import store_versions as sv  # noqa: PLC0415

    read = sv.reader(blobs)
    excl = excl if excl is not None else dd.TargetExclusions()
    pinned = identity_less if identity_less is not None else dd.identity_less_sets()
    root = Path(far_label_dir)
    want = set(include_sets) if include_sets else None
    listed = excl.sets
    games = []
    for d in sorted(root.iterdir()):
        man = d / "manifest.json"
        if want is not None and d.name not in want:
            continue
        if not man.exists():
            if (d / "labels.json").is_file():
                # a person's labels with no manifest: their game and clip are unknown. Only a
                # pinned identity-less set may be left out; any other fails (round 13)
                why = dd.leave_out_unresolved(
                    d.name,
                    dd.UnresolvedGameError(
                        f"{d}: labels.json with no manifest.json, so its game is unknown."
                    ),
                    pinned,
                )
                if left_out is not None:
                    left_out[d.name] = why
                print(f"  LEFT OUT {d.name}: {why}", flush=True)
            continue
        if d.name in listed:
            # these sets read clicks straight from labels.json, past load_human_labels: a set
            # on the exclusion list (DECISIONS 2026-12-05 (g)) must not reappear here
            raise dd.ExcludedTargetError(
                f"{d}: review set is on the exclusion list; refusing to train on it"
            )
        m = json.loads(read(man).decode("utf-8"))
        # CRITICAL eval-leak guard: a held-out game (the gate games, Irondequoit 06.15) is
        # skipped by its canonical ID, read from the game.json beside its clip, whatever the
        # set or clip is called; a set whose game is unresolvable is left out whole
        try:
            _name, game_id = excl.set_identity(d, m, read)
        except dd.UnresolvedGameError as e:
            why = dd.leave_out_unresolved(d.name, e, pinned)  # unpinned: hard fail
            if left_out is not None:
                left_out[d.name] = why
            print(f"  LEFT OUT {d.name}: {why}", flush=True)
            continue
        # every set the build sees gets a disposition in the store record (round 13)
        if game_id in dd.HELD_OUT_GAMES:
            if left_out is not None:
                left_out[d.name] = "held out (" + game_id + ")"
            continue
        # identity first, then the rest: a set without labels is skipped only once its game
        # is known (an unpinned unresolvable set fails above whatever else it lacks)
        if not (d / "labels.json").is_file():
            if left_out is not None:
                left_out[d.name] = "no labels.json"
            continue
        labels = _ball_labels(d / "labels.json", excl, m, read)
        if not labels:
            if left_out is not None:
                left_out[d.name] = "no ball click by a person"
            continue
        gjp = dd.set_game_json_path(m)
        gjson = json.loads(read(gjp).decode("utf-8"))
        # the set's frames on the one shared basis: a segment clip's labels are local to that
        # segment and move to game-wide frames here, so the decoder cuts the frame the person
        # labelled (it used to read them as game-wide: the wrong segment's frame, round 12)
        from training.data_prep.segment_decode import (  # noqa: PLC0415
            FrameBasis,
            require_known_basis,
        )

        basis = FrameBasis(m["clip"], gjson.get("segments"), m.get("frames"))
        require_known_basis(d.name, m["clip"], gjson, basis)
        clip_p = Path(m["clip"])
        set_game_dir = clip_p if clip_p.is_dir() else clip_p.parent
        if clip_p.is_dir():
            from training.data_prep.segment_decode import (
                game_probe_clip,  # noqa: PLC0415
            )

            set_video = game_probe_clip(set_game_dir, gjson, f"{d.name} clip")
        else:
            set_video = clip_p
        if basis.kind == "own_clip":
            # a trim or corrected copy: its labels are its own local frames, decoded from the
            # clip itself (strict: a label past its end refuses the build)
            mapped = dict(labels)
        else:
            mapped = {}
            for fi, xy in labels.items():
                g = basis.to_global(fi)
                if g is None:
                    raise SystemExit(
                        f"{d.name}: frame_idx {fi} has no place on {game_id}'s segments; "
                        "refusing"
                    )
                mapped[g] = xy
        games.append(
            {
                "canonical_game_id": game_id,
                "game_id": d.name,
                "set_dir": str(d),
                # the folder whose game.json named the game: the clip must be in it
                "game_dir": str(set_game_dir),
                # a folder clip: probed through one of its recordings (frames: the segments)
                "video": str(set_video),
                "game_json": gjson,
                # the set's own polygon (the one its queue and the human-crop build use), parsed
                # from its hashed manifest; the name map only when it records none (round 16)
                "polygon": m["polygon"]
                if m.get("polygon")
                else _set_polygon(d.name, read),
                "labels": mapped,
                "frame_basis": basis.kind,
                # the set's own rotation when its manifest records one, 0 included (round 15)
                "video_rotation": m.get("video_rotation"),
                "split": "train",
            }
        )
    for g in games:
        dd.require_not_held_out(g["canonical_game_id"], f"far-label set {g['game_id']}")
    return games


def require_positive_depth(items: list[dict], store, flag: str) -> None:
    """Hard-fail when a depth-consuming flag runs on a store whose positives lack depth.

    The depth datasets used to substitute a silent mid-field default for a missing
    ``depth`` key, so ``--dynamic-sigma`` on a depth-less (or PARTIALLY recorded)
    store trained those positives at one constant σ without erroring. Partial
    stores are the dangerous case — they look depth-ready but aren't.
    """
    pos = [r for r in items if r.get("x") is not None]
    missing = sum(1 for r in pos if "depth" not in r)
    if missing:
        raise SystemExit(
            f"{flag}: {missing}/{len(pos)} positive crops in {store} have no 'depth' "
            "field. Rebuild with record_depth=True or backfill depth first — a "
            "partial store would silently train those positives at a default depth."
        )


# Dataset variants live at MODULE level: Windows DataLoader workers use spawn,
# which pickles the dataset by qualified name — a class defined inside main()
# dies with "Can't get local object" the moment num_workers > 0.
class _DepthDataset(HeatmapCropDataset):
    """Adds per-sample field depth (positives) so the loss can far-band weight.

    Returns ``(stack, tgt, far_factor)`` where ``far_factor = 1-depth`` for
    positives (1 at the far touchline, 0 near) and 0 for negatives. Only used
    when ``--far-weight > 0``; the default path uses the unchanged
    ``HeatmapCropDataset`` (byte-identical to the curve)."""

    def __getitem__(self, i):
        import random

        import numpy as _np
        import torch

        from training.data_prep.heatmap_dataset import gaussian_heatmap

        r = self.items[i]
        stack = self.load_crop(r["file"]).astype(_np.float32) / 255.0
        if r["x"] is None:
            tgt = _np.zeros((self.crop, self.crop), _np.float32)
            far = 0.0
        else:
            tgt = gaussian_heatmap(self.crop, self.crop, r["x"], r["y"], self.sigma)
            # depth is guaranteed by require_positive_depth() at startup; a
            # KeyError here means the guard was bypassed — fail loudly.
            far = float(1.0 - r["depth"])  # far touchline -> 1.0
        if self.augment and random.random() < 0.5:
            stack = _np.ascontiguousarray(stack[:, :, ::-1])
            tgt = _np.ascontiguousarray(tgt[:, ::-1])
        return (
            torch.from_numpy(stack),
            torch.from_numpy(tgt[None]),
            torch.tensor(far, dtype=torch.float32),
        )


class _DynSigmaDataset(HeatmapCropDataset):
    """Experiment A: per-sample target sigma = sigma_far + (sigma_near - sigma_far) * depth
    (depth 0=far -> tight gaussian; 1=near -> broad) so the target encodes the ball's
    location-dependent apparent size. Negatives stay all-zero. Returns (stack, tgt)."""

    sigma_far: float = 2.0
    sigma_near: float = 8.0

    def __getitem__(self, i):
        import random

        import numpy as _np
        import torch

        from training.data_prep.heatmap_dataset import gaussian_heatmap

        r = self.items[i]
        stack = self.load_crop(r["file"]).astype(_np.float32) / 255.0
        if r["x"] is None:
            tgt = _np.zeros((self.crop, self.crop), _np.float32)
        else:
            # depth is guaranteed by require_positive_depth() at startup; a
            # KeyError here means the guard was bypassed — fail loudly.
            depth = float(r["depth"])
            sig = self.sigma_far + (self.sigma_near - self.sigma_far) * depth
            tgt = gaussian_heatmap(self.crop, self.crop, r["x"], r["y"], sig)
        if self.augment and random.random() < 0.5:
            stack = _np.ascontiguousarray(stack[:, :, ::-1])
            tgt = _np.ascontiguousarray(tgt[:, ::-1])
        return torch.from_numpy(stack), torch.from_numpy(tgt[None])


class _PersonDataset(HeatmapCropDataset):
    """ph1: adds a person-center target channel from the yolo26n sidecar.

    Returns ``(stack, tgt_2ch, person_valid)``: channel 0 = the unchanged ball
    Gaussian, channel 1 = max-composited person Gaussians (σ from box height).
    ``person_valid`` is 1.0 for crops PRESENT in the sidecar (an annotated
    empty crop is a real "no person" label) and 0.0 for absent crops, which
    the loss masks out — partial sidecars train cleanly."""

    persons: dict = {}

    def __getitem__(self, i):
        import random

        import numpy as _np
        import torch

        from training.data_prep.heatmap_dataset import (
            gaussian_heatmap,
            person_center_heatmap,
        )

        r = self.items[i]
        stack = self.load_crop(r["file"]).astype(_np.float32) / 255.0
        if r["x"] is None:
            tgt = _np.zeros((self.crop, self.crop), _np.float32)
        else:
            tgt = gaussian_heatmap(self.crop, self.crop, r["x"], r["y"], self.sigma)
        boxes = self.persons.get(r["file"])
        pvalid = 0.0 if boxes is None else 1.0
        ptgt = person_center_heatmap(self.crop, self.crop, boxes or [])
        if self.augment and random.random() < 0.5:
            stack = _np.ascontiguousarray(stack[:, :, ::-1])
            tgt = _np.ascontiguousarray(tgt[:, ::-1])
            ptgt = _np.ascontiguousarray(ptgt[:, ::-1])
        return (
            torch.from_numpy(stack),
            torch.from_numpy(_np.stack([tgt, ptgt], 0)),
            torch.tensor(pvalid, dtype=torch.float32),
        )


def center_distance_eval(model, ds, device, radius=20, thr=0.5):
    """Recall/precision by peak-vs-target center distance on a crop dataset."""
    import torch

    from training.models.heatmap_net import peak_xy

    model.eval()
    hit = miss = fp = 0
    with torch.no_grad():
        for i in range(len(ds)):
            x, tgt = ds[i]
            logits = model(x[None].to(device))[0, 0]
            px, py, score = peak_xy(logits)
            has_ball = float(tgt.max()) > 0.5
            if has_ball:
                flat = int(torch.argmax(tgt[0]))
                ty, tx = divmod(flat, tgt.shape[-1])
                ok = score >= thr and ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5 <= radius
                hit += ok
                miss += not ok
            elif score >= thr:
                fp += 1
    n = hit + miss
    return {
        "recall": round(hit / n, 3) if n else 0.0,
        "hit": hit,
        "n": n,
        "fp_on_bg": fp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--far-label-dir", default="D:/training_data/far_label")
    ap.add_argument(
        "--include-sets",
        nargs="+",
        default=None,
        help="far-label set names to build from (default: every set). A set whose game "
        "cannot be resolved from its manifest hard-fails the build, so leave it out here",
    )
    ap.add_argument("--out", default="G:/v4bench/hm_ds")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument(
        "--workers",
        type=int,
        default=8,
        help="DataLoader workers; raise to feed a data-starved GPU (was hardcoded 4)",
    )
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="target gaussian sigma. Default None = the store's build-time σ (index "
        "summary; 4.0 on a fresh build). An EXPLICIT value wins over the store "
        "summary — previously the summary silently overrode this flag, so a "
        "--sigma 3 run on a σ=4 store trained at σ=4.",
    )
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument(
        "--human-crops-from",
        default=None,
        help="far-label directory whose person verdicts add human crops to the store as it "
        "is built (build_human_crops.add_human_crops). A store is never appended to later",
    )
    ap.add_argument(
        "--human-crops-exclude",
        default=None,
        help="regex of far-label set names the human crops skip (beside the gate games); "
        "default build_human_crops.DEFAULT_EXCLUDE",
    )
    ap.add_argument("--human-crops-far-margin", type=float, default=400.0)
    ap.add_argument(
        "--human-crops-stabilize",
        action="store_true",
        help="wind-align each set's bands to its first decoded frame (EXP-BALL-57)",
    )
    ap.add_argument("--human-crops-no-hwaccel", action="store_true")
    ap.add_argument(
        "--far-weight",
        type=float,
        default=0.0,
        help=(
            "Far-band positive-loss up-weighting strength K (default 0 = OFF = the "
            "current uniform w=1+30*tgt EXACTLY). When K>0, a positive crop's ball "
            "pixels are additionally scaled by (1 + K*(1-depth)), where depth in "
            "[0,1] is the ball's normalized field depth (0=far touchline, 1=near). "
            "So a far ball weighs up to (1+K)x a near ball, pushing the loss to make "
            "the far ball the strongest peak. Requires a crop store built with "
            "record_depth=True (auto-enabled here when K>0); background/negative "
            "crops are unaffected. K=0 leaves training byte-identical to the curve."
        ),
    )
    ap.add_argument(
        "--base",
        type=int,
        default=24,
        help="HeatmapNet base channel width (24 = the reference_label baseline capacity).",
    )
    ap.add_argument(
        "--runs",
        default=None,
        help="checkpoint dir (default <out>/runs). Set per experiment to avoid clobbering.",
    )
    ap.add_argument(
        "--resume",
        default=None,
        help="warm-start model weights from this checkpoint (fine-tune, e.g. a hard-neg pass "
        "on top of best.pt) instead of training from scratch.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed torch/numpy/python RNGs for reproducible runs. EXP-BALL-55: an "
        "unseeded identical-protocol pair differed by 0.078 far-argmax on held-out "
        "— argmax comparisons need seeds or replicates. Default None = unseeded "
        "(legacy behavior).",
    )
    ap.add_argument(
        "--index-version",
        type=int,
        default=None,
        help="train on this exact immutable index_vN.json snapshot of the store "
        "(default None = pin + use the CURRENT index.json). EXP-BALL-55: stores "
        "were mutated in place between runs; every run now records its data.",
    )
    ap.add_argument(
        "--patience",
        type=int,
        default=None,
        help="early-stop after N epochs without a val-recall improvement (default off). "
        "best.pt is checkpointed at the peak either way, so this only saves wall-clock "
        "— df3 spent 23 of 40 epochs past its ep-17 peak; hn4 peaked at ep 5.",
    )
    ap.add_argument(
        "--dynamic-sigma",
        action="store_true",
        help="Experiment A (dynamic ball size): per-sample target gaussian sigma scales with the "
        "ball's field DEPTH to match the real perspective size gradient. CropIsoWarp preserves "
        "perspective (see EXP-BALL-49 correction), so ball apparent size runs ~4px (far) -> ~17px "
        "(near) — fixed sigma=4 fits near but is ~4x too broad for far. Suggested --sigma-far ~1.5, "
        "--sigma-near ~5. Records depth (like --far-weight); train from scratch.",
    )
    ap.add_argument(
        "--sigma-far",
        type=float,
        default=1.5,
        help="target sigma at depth=0 (far touchline, ~4px ball) when --dynamic-sigma",
    )
    ap.add_argument(
        "--sigma-near",
        type=float,
        default=5.0,
        help="target sigma at depth=1 (near touchline, ~17px ball) when --dynamic-sigma",
    )
    ap.add_argument(
        "--input-encoding",
        choices=("gray3", "diff3", "diff5", "gray3geo"),
        default="gray3",
        help="input encoding applied in front of the net (and baked into the ONNX "
        "graph at export — the external contract stays raw gray frames). gray3 = "
        "identity (legacy, byte-identical). diff3 = (g_t, g_{t-1}-g_{t-2}, "
        "g_t-g_{t-1}) signed frame differences — see EncodingPrelude. gray3geo = "
        "gray frames + a 4th GEOMETRY channel (expected ball diameter per pixel "
        "from the field polygon); requires a geo_channel store.",
    )
    ap.add_argument(
        "--person-sidecar",
        default=None,
        help="REFUSED (round 9): a detector's person boxes as loss targets, no person "
        "confirming them (DECISIONS 2026-12-05 (g)); the person-head code below the refusal "
        "is kept for a future person-confirmed sidecar. Was: "
        "ph1: JSON sidecar {crop_file: [[x1,y1,x2,y2,conf], ...]} of yolo26n "
        "person boxes on the stored crops (no store rebuild). Enables the out_ch=2 "
        "ball+person multi-task head: channel 1 learns person centers so shared "
        "features separate a 22cm ball from a 22cm head (EXP-BALL-47). Crops "
        "absent from the sidecar are MASKED out of the person loss; the ball "
        "channel/loss is unchanged. Runtime slices channel 0 — no product change.",
    )
    ap.add_argument(
        "--person-weight",
        type=float,
        default=0.5,
        help="λ on the person-channel loss (only with --person-sidecar)",
    )
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    if args.seed is not None:
        import random as _random

        import numpy as _np

        torch.manual_seed(args.seed)
        _np.random.seed(args.seed)
        _random.seed(args.seed)
        print(f"SEED: {args.seed}", flush=True)

    from training.data_prep.heatmap_dataset import (
        HeatmapCropDataset,
        build_heatmap_crops,
    )
    from training.models.heatmap_net import HeatmapNet

    far_on = args.far_weight > 0.0
    dyn_on = args.dynamic_sigma
    geo_on = args.input_encoding == "gray3geo"

    from training.data_prep import store_versions as sv

    out = Path(args.out)
    hc_opts = None
    if args.human_crops_from and (geo_on or far_on or dyn_on):
        # human crops are 3-channel and record no depth: they cannot join a geo-channel or
        # depth-recording store
        raise SystemExit(
            "--human-crops-from builds 3-channel crops without depth; it cannot join a "
            "gray3geo, --far-weight or --dynamic-sigma store"
        )
    if args.human_crops_from:
        from training.cli.build_human_crops import DEFAULT_EXCLUDE

        hc_opts = {
            "exclude": args.human_crops_exclude or DEFAULT_EXCLUDE,
            "far_margin": args.human_crops_far_margin,
            "stabilize": args.human_crops_stabilize,
            "hwaccel": not args.human_crops_no_hwaccel,
        }
    # how a store is built (resolved paths: two spellings of one directory are one);
    # an existing store built otherwise is not used. What it was built FROM is its inputs
    # (far_label_inputs), re-hashed whenever it is used.
    build_args = {
        "far_label_dir": str(Path(args.far_label_dir).resolve()),
        "include_sets": args.include_sets,
        "crop": args.crop,
        "human_crops_from": (
            str(Path(args.human_crops_from).resolve())
            if args.human_crops_from
            else None
        ),
        "human_crops": hc_opts,
        "geo_channel": geo_on,
        "record_depth": far_on or dyn_on,
    }
    # a store is built once, into a new directory: staged, checked, given its completion
    # record and renamed into place; never appended to or rebuilt in place (DECISIONS
    # 2026-12-05 (g), round 8). An existing --out is only ever read.
    if not out.exists():
        excl = dd.TargetExclusions()
        # every file the build may read, hashed BEFORE any is read; what the build used is
        # hashed again after it and must match (store_versions.require_same_inputs)
        blobs = sv.ReadOnce()
        before = far_label_inputs_by_set(
            far_label_set_dirs(args.far_label_dir, args.include_sets)
            + far_label_set_dirs(args.human_crops_from),
            blobs=blobs,
        )
        blobs.seal()  # the build parses only what was hashed
        left_out: dict[str, str] = {}
        identity_less = dd.identity_less_sets()
        games = assemble_games(
            args.far_label_dir,
            args.include_sets,
            excl=excl,
            left_out=left_out,
            identity_less=identity_less,
            blobs=blobs,
        )
        if args.include_sets:
            got = {g["game_id"] for g in games}
            gone = sorted(set(args.include_sets) - got)
            if gone:
                raise SystemExit(
                    f"--include-sets named sets that gave no games: {gone}"
                )
        val_ids = {g["game_id"] for g in games if g["split"] == "val"}
        print(f"assembled {len(games)} games; val={val_ids}", flush=True)
        staging = sv.staging_for(out)
        used = [g["set_dir"] for g in games]
        try:
            summary = build_heatmap_crops(
                games,
                staging,
                crop=args.crop,
                sigma=4.0 if args.sigma is None else args.sigma,
                val_game_ids=val_ids,
                record_depth=far_on or dyn_on,
                geo_channel=geo_on,
                excluded_targets=excl.summary(),
                provenance=dd.CLEAN,  # far-label sets: a person's clicks only
            )
            print("dataset:", summary, flush=True)
            if args.human_crops_from:
                from training.cli.build_human_crops import add_human_crops

                hc = add_human_crops(
                    staging,
                    Path(args.human_crops_from),
                    crop=args.crop,
                    blobs=blobs,
                    **hc_opts,
                )
                # asked for human crops: a set that failed, or none at all, stops the build
                if hc["sets_failed"] or not hc["items_added"]:
                    raise SystemExit(
                        f"human crops: {hc['items_added']} added; failed sets "
                        f"{hc['sets_failed']}. The store is not published."
                    )
                used += hc["sets_used"]
            built = json.loads((staging / "index.json").read_text())
            dd.require_store_exclusions(built, f"crop store {out} (as built)")
            sv.require_uniform_crops(staging)
            # what the build used, hashed again: per set, exactly what was hashed before it
            # read them (no member gone, none new, none changed)
            after = far_label_inputs_by_set(used, required=True)
            for k, group in after.items():
                sv.require_same_inputs(
                    before.get(k, {}), group, f"crop store {out} ({k or 'lists'})"
                )
            inputs = {f: v for group in after.values() for f, v in group.items()}
            dd.require_clean(
                (built.get("summary") or {}).get("provenance"),
                f"crop store {out} (as built)",
            )
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        sv.publish_store(
            staging,
            out,
            {
                "lineage": dd.CLEAN,
                "builder": "train_v4_heatmap",
                "build_args": build_args,
                "inputs": inputs,
                "sets_left_out": left_out,
                "identity_less_sets_sha256": identity_less["sha256"],
                "excluded_targets": excl.summary(),
            },
        )
    # every file read once and checked against the completion record; the run trains from
    # these parsed bytes and checks each crop it reads (never a re-read index file)
    verified = sv.load_verified_store(out)
    rec = verified["record"]
    if rec.get("lineage") != dd.CLEAN:
        raise SystemExit(
            f"{out}: lineage {rec.get('lineage')!r}, not {dd.CLEAN}; refusing"
        )
    # an existing store is used only if it was built as this run asks, from inputs that
    # are still the same bytes (a verdict corrected since, a new exclusion list: refused)
    if rec.get("builder") == "train_v4_heatmap":
        if rec.get("build_args") != build_args:
            raise SystemExit(
                f"{out} was built with {rec.get('build_args')}, this run asks for "
                f"{build_args}; build a new store (a new --out)"
            )
    elif args.human_crops_from or args.include_sets:
        raise SystemExit(
            f"{out} was built by {rec.get('builder')!r}; --human-crops-from/--include-sets "
            "would be ignored. Build a new store with them"
        )
    sv.require_inputs_unchanged(rec.get("inputs"), f"crop store {out}")

    # the EXACT index this run trains on (a pinned --index-version included) must carry a record
    # of the CURRENT exclusion list for its build, every mining round and every human-crop
    # append (DECISIONS 2026-12-05 (g)); anything older is refused, never reused
    if args.index_version not in (None, 1):
        raise SystemExit(
            "--index-version: a store has one version (v1) since stores are immutable"
        )
    trained_index, _v, _s = verified["index"], 1, verified["index_sha256"]
    dd.require_store_exclusions(
        trained_index, f"crop store {out} (index v{_v or 'current'})"
    )
    assert isinstance(
        trained_index, dict
    )  # require_store_exclusions refuses a bare list
    # only a person's labels train a selectable detector (DECISIONS 2026-12-05 (g))
    dd.require_clean(
        (trained_index.get("summary") or {}).get("provenance"),
        f"crop store {out} (index v{_v or 'current'})",
    )
    # gray3geo <-> geo store must agree BOTH ways: a 3-ch store under gray3geo
    # feeds the net a missing channel; a 4-ch geo store under gray3 crashes the
    # first conv at best and silently retrains on geometry at worst.
    store_summary = trained_index.get("summary", {})
    store_geo = bool(store_summary.get("geo_channel"))
    if geo_on != store_geo:
        raise SystemExit(
            f"--input-encoding {args.input_encoding!r} on store {out} with "
            f"geo_channel={store_geo} — encoding and store must match "
            "(rebuild the store with/without geo_channel, or change the encoding)."
        )

    person_on = args.person_sidecar is not None
    if person_on:
        # the sidecar's boxes are a detector's (YOLO person) outputs used as loss targets,
        # with no person confirming them: no model trains on another model's outputs
        # (DECISIONS 2026-12-05 (g)), and this trainer reads only CLEAN stores
        raise SystemExit(
            "--person-sidecar trains on a detector's person boxes no person confirmed; "
            "refused (DECISIONS 2026-12-05 (g))"
        )
    if person_on and (dyn_on or far_on):
        raise SystemExit(
            "--person-sidecar cannot combine with --dynamic-sigma/--far-weight yet "
            "(dataset variants are not composed); run them as separate experiments."
        )
    if dyn_on:
        ds_cls: type = _DynSigmaDataset
    elif far_on:
        ds_cls = _DepthDataset
    elif person_on:
        ds_cls = _PersonDataset
    else:
        ds_cls = HeatmapCropDataset
    # train on exactly the index checked above: its pinned snapshot, and the same bytes (sha)
    tr = ds_cls(out, "train", args.crop, args.sigma, verified=verified)
    if dyn_on or far_on:
        require_positive_depth(
            tr.items, out, "--dynamic-sigma" if dyn_on else "--far-weight"
        )
    if dyn_on:
        tr.sigma_far = args.sigma_far
        tr.sigma_near = args.sigma_near
    if person_on:
        sidecar = json.loads(Path(args.person_sidecar).read_text())
        tr.persons = sidecar
        n_annot = sum(1 for r in tr.items if r["file"] in sidecar)
        print(
            f"person sidecar: {len(sidecar)} annotated crops "
            f"({n_annot}/{len(tr.items)} of train; rest masked)",
            flush=True,
        )
    va = HeatmapCropDataset(out, "val", args.crop, args.sigma, verified=verified)
    if tr.index_sha != _s or va.index_sha != _s:
        raise SystemExit(
            f"crop store {out}: the index changed between its check (sha {_s}) and loading "
            f"(train {tr.index_sha}, val {va.index_sha}); refusing"
        )
    print(
        f"train crops={len(tr)} val crops={len(va)} far_weight={args.far_weight}",
        flush=True,
    )
    print(
        f"DATA: store={out} index_v{tr.index_version} sha={tr.index_sha}"
        + (" (UNPINNED - store not writable)" if tr.index_version == 0 else ""),
        flush=True,
    )
    if len(tr) == 0:
        raise SystemExit("no training crops — label some far balls first")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dl = DataLoader(
        tr,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
        pin_memory=True,
    )
    from training.models.heatmap_net import DetectorWithEncoding, EncodingPrelude

    # net input width follows the encoding (diff5 widens to 5 ch); the EXTERNAL
    # contract stays 3 raw gray frames — the prelude derives extra channels
    # in-graph (same trick load_detector_checkpoint uses to rebuild from ckpts).
    prelude = EncodingPrelude(args.input_encoding).to(dev)
    model = HeatmapNet(
        in_frames=prelude.out_channels,
        in_ch_per_frame=1,
        base=args.base,
        out_ch=2 if person_on else 1,
    ).to(dev)
    # gray3 prelude is the identity, so the default path is byte-identical to the
    # pre-encoding trainer (guarded by test). The prelude runs in front of the net
    # here AND inside the exported ONNX graph — one module, no train/infer skew.
    eval_model = DetectorWithEncoding(prelude, model)
    warm_start = None
    if args.resume:
        # read once; the checkpoint must be this trainer's CLEAN output under the current
        # exclusion list (an arbitrary checkpoint could carry excluded or model targets),
        # and its identity goes into this run's checkpoint
        import hashlib as _hashlib  # noqa: PLC0415
        import io as _io  # noqa: PLC0415

        rblob = Path(args.resume).read_bytes()
        warm_start = {
            "path": str(Path(args.resume).resolve()),
            "sha256": _hashlib.sha256(rblob).hexdigest(),
        }
        rck = torch.load(_io.BytesIO(rblob), map_location=dev)
        del rblob
        require_resumable(rck, args.resume, store_record_digest(rec))
        rck_enc = rck.get("encoding", "gray3") if "model" in rck else "gray3"
        if rck_enc != args.input_encoding:
            raise SystemExit(
                f"--resume checkpoint was trained with encoding={rck_enc!r} but this "
                f"run is --input-encoding {args.input_encoding!r} — warm-starting "
                "across encodings silently mismatches what layer 1 learned."
            )
        model.load_state_dict(rck["model"] if "model" in rck else rck)
        print(f"resumed (warm-start) from {args.resume}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    runs = Path(args.runs) if args.runs else (out / "runs")
    runs.mkdir(parents=True, exist_ok=True)
    best = -1.0
    best_ep = -1
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for batch in dl:
            pv = None
            if far_on:
                x, tgt, far = batch
                far = far.to(dev).view(-1, 1, 1, 1)
            elif person_on:
                x, tgt, pv = batch
                pv = pv.to(dev).view(-1, 1, 1, 1)
            else:
                x, tgt = batch
            x, tgt = x.to(dev), tgt.to(dev)
            pred = torch.sigmoid(model(prelude(x)))
            if person_on:
                # ball channel: the unchanged weighted MSE. person channel: same
                # form, masked to sidecar-annotated samples (pv), scaled by λ —
                # unannotated crops contribute NOTHING to channel 1.
                bt, pt = tgt[:, 0:1], tgt[:, 1:2]
                loss = ((1.0 + 30.0 * bt) * (pred[:, 0:1] - bt) ** 2).mean()
                loss = (
                    loss
                    + args.person_weight
                    * (pv * (1.0 + 30.0 * pt) * (pred[:, 1:2] - pt) ** 2).mean()
                )
            else:
                # emphasize the (rare) ball pixels: weighted MSE.
                w = 1.0 + 30.0 * tgt
                if far_on:
                    # Far-band up-weighting: scale ONLY the positive (ball-pixel)
                    # weight by (1 + K*far_factor) so far balls dominate the loss.
                    # tgt acts as the positive mask, so background weight (the
                    # leading 1.0) is untouched. K=0 collapses to exactly w=1+30*tgt.
                    w = 1.0 + 30.0 * tgt * (1.0 + args.far_weight * far)
                loss = (w * (pred - tgt) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        metrics = (
            center_distance_eval(eval_model, va, dev) if len(va) else {"recall": 0.0}
        )
        print(
            f"epoch {ep + 1}/{args.epochs} loss={tot / max(len(dl), 1):.4f} "
            f"val={metrics}",
            flush=True,
        )
        if metrics["recall"] >= best:
            best = metrics["recall"]
            best_ep = ep
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": ep,
                    "encoding": args.input_encoding,
                    "base": args.base,
                    "out_ch": 2 if person_on else 1,
                    "store": str(out),
                    "index_version": tr.index_version,
                    "index_sha": tr.index_sha,
                    "seed": args.seed,
                    # what it was trained on and from (a later --resume checks these)
                    "lineage": dd.CLEAN,
                    "excluded_targets": store_summary.get("excluded_targets"),
                    "held_out_games_sha256": dd.held_out_digest(),
                    "store_record_sha256": store_record_digest(rec),
                    "warm_start": warm_start,
                },
                runs / "best.pt",
            )
        elif args.patience is not None and ep - best_ep >= args.patience:
            print(
                f"EARLY STOP at epoch {ep + 1}: no val improvement in "
                f"{args.patience} epochs (best {best} @ epoch {best_ep + 1})",
                flush=True,
            )
            break
    print(f"DONE best_val_recall={best}", flush=True)


if __name__ == "__main__":
    main()
