"""Shared pieces of the tile-gate / small-tile-detector experiment (torch-free).

Two models learn from detector B's own per-tile output on the production tile grid
(``detr_detector.tile_origins(field_band_rect(polygon))``, 560 px tiles):

- the *tile gate*: one score per tile, "would B report a ball-like row here"; tiles under a
  threshold are skipped and B stays the final decision-maker on the tiles that run;
- the *small tile detector*: rows ``(x, y, score, size)`` in B's own format and score scale, to
  replace B's rows on tiles where its rows match B's on held-out games.

Both read five channels per tile: RGB of the sampled frame k and the grey (luma) of frames k-2 and
k+2. Every frame of a game is decoded anyway, so k-2 and k+2 cost a colour conversion, not a decode.
"""

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np

from video_grouper.inference.detr_detector import TILE, field_band_rect, tile_origins

# Evaluation-only games: no frame of these may enter a training or validation set.
GATE_GAMES = frozenset(
    {
        "heat__2026.05.31_vs_Spencerport_gold_2_away",
        "heat__2026.07.12_vs_Niagara_Falls_Soccer_Club_away",
        "heat__2026.07.06_vs_Chili_Vortex_away",
        "flash__2026.05.09_vs_Cleveland_Force_SC_White_home",
    }
)
# Not gate games, but they share a venue (and in two cases the opponent or the date) with one, so
# they would make gate scores look better than a new venue would: also kept out of training.
SAME_VENUE_AS_GATE = frozenset(
    {
        "heat__2026.05.30_vs_Spencerport_gold_2_away",  # day before Spencerport, same opponent
        "heat__2026.05.31_vs_West_Seneca_Sc_away",  # same date as Spencerport
        "heat__2026.05.31_vs_West_Seneca_Sc_away_14.40",
        "heat__2026.05.27_vs_Chili_Vortex_away",  # same opponent and venue as Chili
        "flash__2026.03.21_vs_Cuyahoga_Valley_SA_home",  # Flash home field = Cleveland's venue
        "flash__2026.05.10_vs_Upper_90_FC_home",
        "flash__2026.05.10_vs_Upper_90_FC_home_11.19",
    }
)
NOT_FOR_TRAINING = GATE_GAMES | SAME_VENUE_AS_GATE

GATE_SIZE = 280  # the gate reads a tile at half scale
SMALL_SIZE = 512  # the small detector reads a tile as B does (560 -> 512)
JPEG_QUALITY = 95


def refuse_excluded(game_id: str) -> None:
    if game_id in NOT_FOR_TRAINING:
        raise SystemExit(
            f"refused: {game_id} is evaluation-only (or shares a gate venue)"
        )


def band_tiles(polygon, w: int, h: int) -> list[tuple[int, int]]:
    """B's tile origins for a game, exactly as the product computes them."""
    return tile_origins(field_band_rect(np.asarray(polygon, float), w, h))


def cut_tile(
    img: np.ndarray, origin, read_origin=(0, 0)
) -> tuple[np.ndarray, int, int]:
    """A TILE x TILE cut at ``origin`` (source px) from ``img`` whose top-left is ``read_origin``;
    zero padded right/bottom like ``DetrBoxDetector._tile``. Returns (tile, th, tw)."""
    x, y = origin[0] - read_origin[0], origin[1] - read_origin[1]
    t = img[y : y + TILE, x : x + TILE]
    th, tw = t.shape[:2]
    if th < TILE or tw < TILE:
        pad = [(0, TILE - th), (0, TILE - tw)] + [(0, 0)] * (t.ndim - 2)
        t = np.pad(t, pad)
    return np.ascontiguousarray(t), th, tw


def five_channels(
    rgb: np.ndarray, grey_m2: np.ndarray, grey_p2: np.ndarray, size: int
) -> np.ndarray:
    """uint8 HxWx3 RGB + two HxW greys (TILE px) -> float32 5 x size x size, scaled to [0, 1].
    INTER_AREA for the half-scale gate, INTER_LINEAR (B's resize) for the 512 detector."""
    interp = cv2.INTER_AREA if size <= TILE // 2 else cv2.INTER_LINEAR
    a = cv2.resize(rgb, (size, size), interpolation=interp)
    b = cv2.resize(grey_m2, (size, size), interpolation=interp)
    c = cv2.resize(grey_p2, (size, size), interpolation=interp)
    x = np.concatenate([a, b[..., None], c[..., None]], axis=2)
    return np.ascontiguousarray(x.transpose(2, 0, 1), np.float32) / 255.0


def jpeg(img: np.ndarray) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    assert ok
    return buf.reshape(-1)


def unjpeg(buf: np.ndarray, grey: bool) -> np.ndarray:
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR)


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_head_tail(path, n=64 << 20) -> str:
    """Cheap video identity: sha256 of size + first and last ``n`` bytes (recorded as such)."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(p, "rb") as f:
        h.update(f.read(n))
        f.seek(max(0, size - n))
        h.update(f.read(n))
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save_npz(path: Path, arrays: dict) -> None:
    """Write via a buffer then rename, so a killed job never leaves a half file under the name."""
    tmp = path.with_suffix(".tmp")
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    tmp.write_bytes(bio.getvalue())
    tmp.replace(path)


# --- model geometry and decoding (shared by training, evaluation and inference) ---
MODELS = {
    # name: input size, output stride (input px per output cell)
    "gate": {"size": GATE_SIZE, "stride": 8},
    "small": {"size": SMALL_SIZE, "stride": 4},
}


def native_per_cell(kind: str) -> float:
    m = MODELS[kind]
    return TILE / m["size"] * m["stride"]


def heat_targets(rows, kind: str) -> np.ndarray:
    """Soft heatmap target for one tile: a Gaussian per B row (tile px) centred on the row's cell,
    peak = B's score, max over rows. sigma (cells) = max(0.6, size / (4 x native px per cell))."""
    m = MODELS[kind]
    n = m["size"] // m["stride"]
    npc = native_per_cell(kind)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    t = np.zeros((n, n), np.float32)
    for x, y, s, d in rows:
        # centred on the row's cell (CenterNet): the peak cell equals B's score exactly; the
        # offset head carries the sub-cell position
        cx, cy = float(np.floor(x / npc)), float(np.floor(y / npc))
        sig = max(0.6, d / (4 * npc))
        t = np.maximum(
            t, s * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig))
        )
    return t


def decode_small(
    heat: np.ndarray,
    size: np.ndarray,
    off: np.ndarray,
    floor: float = 0.05,
    top_k: int = 20,
):
    """One tile's small-detector outputs (heat sigmoid [n,n], size log-native-px [n,n], offset
    cells [2,n,n]) -> rows (x, y, score, size) in tile px: 3x3 local maxima >= floor, best top_k."""
    npc = native_per_cell("small")
    mx = cv2.dilate(heat, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero((heat >= mx) & (heat >= floor))
    order = np.argsort(-heat[ys, xs])[:top_k]
    out = []
    for i in order:
        y, x = ys[i], xs[i]
        out.append(
            (
                float((x + 0.5 + off[0, y, x]) * npc),
                float((y + 0.5 + off[1, y, x]) * npc),
                float(heat[y, x]),
                float(np.exp(size[y, x])),
            )
        )
    return out
