"""Score every epoch of a control fold and pick from them: the rule is in PLAN.md, 2026-12-30."""

import cv2
import numpy as np

from video_grouper.inference.detr_detector import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MERGE_RADIUS,
    TILE,
    TOP_K,
    decode,
    merge,
)

FIND, WIDTHS = 0.2, 3.0
INPUT = 512
PATIENCE, MIN_DELTA = 5, 0.001  # the 12-05 early stop
FIRST = 24  # sel24 chooses among the first 24 epochs


def load_tiles(folder, meta) -> np.ndarray:
    """The tiles resized as the product resizes them, RGB, uint8."""
    out = np.empty((len(meta), INPUT, INPUT, 3), np.uint8)
    for i, m in enumerate(meta):
        bgr = cv2.imread(str(folder / m["file"]), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (TILE, TILE):
            raise SystemExit(f"refused: {m['file']} is not a {TILE} px tile")
        out[i] = cv2.resize(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            (INPUT, INPUT),
            interpolation=cv2.INTER_LINEAR,
        )
    return out


def outputs(module, tiles: np.ndarray, batch: int = 16):
    """``(boxes, logits)`` for every tile from a torch model in eval mode."""
    import torch  # noqa: PLC0415

    device = next(module.parameters()).device
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    with torch.inference_mode():
        for i in range(0, len(tiles), batch):
            x = torch.from_numpy(tiles[i : i + batch]).to(device)
            x = (x.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            out = module(x)
            yield from zip(
                out["pred_boxes"].float().cpu().numpy(),
                out["pred_logits"].float().cpu().numpy(),
                strict=True,
            )


def figures(meta, results) -> dict:
    """Per source: balls found (far and near apart) and finds on the ball-free tiles."""
    out = {
        s: dict.fromkeys(
            ("far", "far_found", "near", "near_found", "free_tiles", "false"), 0
        )
        for s in ("cleveland", "unused")
    }
    for m, (boxes, logits) in zip(meta, results, strict=True):
        finds = merge(decode(boxes, logits, TILE, FIND), MERGE_RADIUS, TOP_K)
        t = out[m["source"]]
        if "cx" in m:
            reach = (WIDTHS * m["side"]) ** 2
            found = any(
                (x - m["cx"]) ** 2 + (y - m["cy"]) ** 2 <= reach for x, y, *_ in finds
            )
            t[m["band"]] += 1
            t[m["band"] + "_found"] += found
        else:
            t["free_tiles"] += 1
            t["false"] += len(finds)
    return out


def flat(epoch: int, map_50_95: float, fig: dict) -> dict:
    """One row of the per-epoch table: figures only."""
    row = {"epoch": epoch, "cleveland_ema_map_50_95": map_50_95}
    for source, t in fig.items():
        row |= {f"{source}_{k}": v for k, v in t.items()}
        row[f"{source}_far_recall"] = t["far_found"] / t["far"]
        row[f"{source}_near_recall"] = t["near_found"] / t["near"]
        row[f"{source}_false_per_tile"] = t["false"] / t["free_tiles"]
    for k in ("far_recall", "near_recall", "false_per_tile"):
        row[f"pooled_{k}"] = (row[f"cleveland_{k}"] + row[f"unused_{k}"]) / 2
    return row


def reference_epoch(maps: list[float]) -> int:
    """The checkpoint the 12-05 run would have kept: early stop, then the best mAP50-95."""
    best, wait, last = float("-inf"), 0, len(maps) - 1
    for i, v in enumerate(maps):
        if v - MIN_DELTA > best:
            best, wait = v, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                last = i
                break
    return max(range(last + 1), key=lambda i: (maps[i], -i))


def select(rows: list[dict], reference: dict, upto: int) -> dict:
    """Highest far recall on Cleveland among the epochs that keep the reference's near recall
    and do not add false finds; the earliest of those within half a point of the best."""
    false = reference["cleveland_false"]
    cap = false + 2 if false < 20 else 1.10 * false
    near = [
        r
        for r in rows[:upto]
        if r["cleveland_near_recall"]
        >= reference["cleveland_near_recall"] - 0.02 - 1e-9
    ]
    eligible = [r for r in near if r["cleveland_false"] <= cap + 1e-9]
    pool = eligible or near
    if not pool:
        return {"epoch": None, "cap_met": False, "cap": cap}
    best = max(r["cleveland_far_recall"] for r in pool)
    epoch = min(
        r["epoch"] for r in pool if r["cleveland_far_recall"] >= best - 0.005 - 1e-9
    )
    return {"epoch": epoch, "cap_met": bool(eligible), "cap": cap}


def picks(rows: list[dict]) -> dict:
    ref = reference_epoch([r["cleveland_ema_map_50_95"] for r in rows])
    return {
        "ref": {"epoch": ref},
        "sel24": select(rows, rows[ref], FIRST),
        "sel40": select(rows, rows[ref], len(rows)),
    }
