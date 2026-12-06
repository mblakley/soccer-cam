r"""Frame-exact extraction from the RAW per-segment camera clips, bypassing the combined video.

Why: the combined video is a **stream-copy concat** of the raw segments (frames are bit-identical —
verified 0.00 mean-abs-diff, including across segment boundaries) plus a realigned audio track, which
makes it VFR. Decoding it end-to-end is slow, and a corrupt packet anywhere crashes the whole decode.
The raw Reolink clips are GOP=20 and VFR. So to pull specific GLOBAL frames (where
``global = segment.global_offset + f``) we decode the raw clips directly:

  * map each wanted global to ``(segment, local f)``,
  * per segment, build the presentation-order PTS list (frame ``f`` has ``pts = pmap[f]``),
  * seek to the keyframe at/before each cluster of wanted frames and decode forward, matching frames
    by PTS.

Corruption-isolated (a bad segment only loses its own frames) and fast (decode ~one GOP per label).
``f`` is presentation order, the same numbering the per-frame sidecars use, so the extracted frame is
identical to the combined video's ``global = offset + f``.

**Stream, don't accumulate.** ``iter_frames_from_segments`` yields ``(global, bgr)`` one at a time in
ascending global order, so callers processing thousands of frames (eval, dataset builds) never hold
more than one frame. ``extract_frames_from_segments`` is a dict convenience for *small* frame sets
only — a full 7680×2160 frame is ~50 MB, so hundreds of them will thrash / OOM a 16 GB box.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np


def _same_dir(a: Path, b: Path) -> bool:
    """One folder, whatever path names it: equal resolved paths, or (a drive letter and the
    UNC share it maps to resolve differently) the same file identity (round 12)."""
    import os  # noqa: PLC0415

    if a == b:
        return True
    try:
        return a.is_dir() and b.is_dir() and os.path.samefile(a, b)
    except OSError:
        return False


def require_in_game_dir(path, game_dir, what: str = "") -> None:
    """Refuse a recording that is not in the game's OWN folder: its real path (links and
    junctions resolved) must sit directly in the game folder's real path. A game.json whose
    video, or a segment, resolves into another game's folder would train that game's frames
    under this game's id (Review gate round 10)."""
    import os  # noqa: PLC0415

    real = Path(os.path.realpath(path))
    home = Path(os.path.realpath(game_dir))
    if not _same_dir(real.parent, home):
        raise SystemExit(
            f"{what or path}: resolves to {real}, outside its game folder {home}; refusing"
        )


def require_within_game_dir(path, game_dir, what: str = "") -> None:
    """Like :func:`require_in_game_dir`, for a recording the archive keeps in a subfolder of
    the game's folder (a trimmed upload): its real path must lie inside the game folder."""
    import os  # noqa: PLC0415

    real = Path(os.path.realpath(path))
    home = Path(os.path.realpath(game_dir))
    if not any(_same_dir(d, home) for d in (real, *real.parents)):
        raise SystemExit(
            f"{what or path}: resolves to {real}, outside its game folder {home}; refusing"
        )


# ---------------------------------------------------------------------------------------------
# The one guarded resolver: every recording a training, evaluation or selector-data producer
# opens is found and opened here (tests/test_excluded_targets.py lints the rest of training/)
# ---------------------------------------------------------------------------------------------


GAME_RECORDING_NAMES = ("combined.mp4", "combined_rotated.mp4")


def is_game_recording_name(clip) -> bool:
    """Whether ``clip`` names one of a game's whole recordings (game-wide frames): its
    directory, ``combined.mp4``, ``combined_rotated.mp4`` or a ``*-raw.mp4``, any case."""
    c = Path(str(clip))
    n = c.name.lower()
    return c.is_dir() or n in GAME_RECORDING_NAMES or n.endswith("-raw.mp4")


def game_recording(game_dir, gj: dict, what: str = "", within: bool = False) -> Path:
    """The game's combined recording: game.json's ``combined_video`` (relative to the game
    folder when relative), else ``combined.mp4``, ``combined_rotated.mp4``, then the first
    ``*-raw.mp4`` in the folder.
    Refused unless it sits directly in the game's own folder (``within``: anywhere inside
    it); refused when there is none."""
    gd = Path(game_dir)
    cv = gj.get("combined_video")
    p = None
    if cv:
        p = Path(cv) if Path(cv).is_absolute() else gd / cv
        if not p.exists():
            p = None
    if p is None:
        # the fixed order the builders always used; a stray copy ("combined - Copy.mp4")
        # never wins
        named = [gd / n for n in GAME_RECORDING_NAMES if (gd / n).is_file()]
        p = (named or sorted(gd.glob("*-raw.mp4")) or [None])[0]
    if p is None:
        raise SystemExit(f"{what or gd}: no recording in {gd}; refusing")
    (require_within_game_dir if within else require_in_game_dir)(
        p, gd, what or f"{gd / 'game.json'} recording"
    )
    return p


def game_probe_clip(game_dir, gj: dict, what: str = "") -> Path:
    """A clip of this game to probe for dimensions: its combined recording when there is one,
    else its first segment's clip (both checked to be in its own folder)."""
    gd = Path(game_dir)
    try:
        return game_recording(gd, gj, what)
    except SystemExit as e:
        if "no recording" not in str(e):
            raise
    segs = sorted(
        gj.get("segments") or [], key=lambda s: int(s.get("global_offset", 0))
    )
    p = next((c for s in segs if (c := gd / f"{s['seg']}.mp4").is_file()), None)
    if p is None:
        raise SystemExit(
            f"{what or gd}: no recording and no segment clip in {gd}; refusing"
        )
    require_in_game_dir(p, gd, what or f"{gd / 'game.json'} first segment")
    return p


def open_recording(path, game_dir, what: str = "", within: bool = False):
    """``av.open`` of a recording, after checking it sits in the game's own folder
    (``within``: anywhere inside it, for an archive that keeps a trimmed upload in a
    subfolder)."""
    import av  # noqa: PLC0415

    if within:
        require_within_game_dir(path, game_dir, what)
    else:
        require_in_game_dir(path, game_dir, what)
    return av.open(str(path))


class FrameBasis:
    """How a far-label set's ``frame_idx`` maps onto its game's recordings. The ONE mapping
    used by the exclusion filter, the heatmap base build and the human-crop build.

    ``kind``:
      * ``"game"``: the clip is one of the game's whole recordings as :func:`game_recording`
        finds them (``combined.mp4``, ``combined_rotated.mp4``, ``*-raw.mp4``, any letter case)
        or its recording directory, so ``frame_idx`` is game-wide (game.json segment offsets;
        the far-label queue builder cuts its strips that way whichever file it records);
      * ``"segment"``: the clip is one of game.json's segment clips, so ``frame_idx`` is local
        to that segment (verified on the server 2026-12-06: a ``__seg12`` set's strips match
        its own local frames, not the game-wide ones);
      * ``"own_clip"``: any other clip (a trim, a corrected copy). Its frames are
        its own; they cannot be placed on game.json's segments, so :meth:`to_segf` is None.

    A manifest that records per-frame ``seg``/``f`` must agree with the clip's basis on every
    frame, or it is refused."""

    def __init__(self, clip, segments, manifest_frames=None):
        self.clip = Path(str(clip))
        self.segments = sorted(
            segments or [], key=lambda s: int(s.get("global_offset", 0))
        )
        self.offs = {s["seg"]: int(s["global_offset"]) for s in self.segments}
        if is_game_recording_name(self.clip):
            self.kind = "game"
        elif self.clip.suffix.lower() == ".mp4" and self.clip.stem.lower() in {
            k.lower() for k in self.offs
        }:
            self.kind = "segment"
            # game.json's own id for it (S1.MP4 is segment s1)
            self.seg_id = next(
                k for k in self.offs if k.lower() == self.clip.stem.lower()
            )
        else:
            self.kind = "own_clip"
        if self.kind != "own_clip" and not self.segments:
            raise SystemExit(f"{self.clip}: game.json has no segments; refusing")
        rec = [
            fr
            for fr in (manifest_frames or [])
            if fr.get("seg") or fr.get("f") is not None
        ]
        for fr in rec:
            if not fr.get("seg") or not isinstance(fr.get("f"), int):
                raise SystemExit(
                    f"{self.clip}: manifest frame {fr.get('frame_idx')} records seg "
                    f"{fr.get('seg')!r} / f {fr.get('f')!r}, not both; refusing"
                )
            fi = int(fr["frame_idx"])
            if self.to_segf(fi) != (str(fr.get("seg")), int(fr["f"])):
                raise SystemExit(
                    f"{self.clip}: the manifest records frame_idx {fi} as "
                    f"{fr.get('seg')}/{fr.get('f')}, which its clip's {self.kind} basis "
                    f"places at {self.to_segf(fi)}; refusing"
                )

    def to_segf(self, fi: int):
        """``(seg, f)`` of ``frame_idx`` on game.json's segments, or None (an ``own_clip``
        set, or a frame past its segment)."""
        fi = int(fi)
        if fi < 0 or self.kind == "own_clip":
            return None
        if self.kind == "segment":
            seg = next(s for s in self.segments if s["seg"] == self.seg_id)
            n = seg.get("frames")
            return (seg["seg"], fi) if n is None or fi < int(n) else None
        for s in reversed(self.segments):
            off = int(s["global_offset"])
            if fi >= off:
                n = s.get("frames")
                return (s["seg"], fi - off) if n is None or fi - off < int(n) else None
        return None

    def to_global(self, fi: int):
        """The game-wide frame of ``frame_idx`` (None when it has no place on the segments)."""
        sf = self.to_segf(fi)
        return None if sf is None else self.offs[sf[0]] + sf[1]

    def decode_segments(self) -> list[dict]:
        """The segment list a decoder takes for this set's (game-wide, for ``game`` and
        ``segment`` sets after :meth:`to_global`) frames: game.json's segments, or for an
        ``own_clip`` set its clip as one synthetic segment (its own local frames)."""
        if self.kind == "own_clip":
            return [own_clip_segment(self.clip)]
        return self.segments


# Far-label sets whose clip is a start-trimmed or partial ``*-raw.mp4`` and whose frames were
# verified game-wide (round 15): their queue showed game.json's segment frames. Checked on the
# server 2026-12-06: chili_dahua_spans' strip f054368.png correlates 1.000 with the segments'
# game-wide frame 54368 and 0.852 with the raw clip's own frame 54368 (127462 frames against
# the segments' 162180).
VERIFIED_GAME_WIDE_RAW_SETS = {"chili_dahua_spans"}


def require_known_basis(set_name: str, clip, gjson: dict, basis: FrameBasis) -> None:
    """Refuse a set whose frame basis the clip's name cannot settle (round 15, Codex r14 (2)):
    (a) an own clip that is the game's configured whole recording (its frames could be the
    queue's game-wide ones); (b) a ``*-raw.mp4`` read as game-wide whose frame count is not
    the segments' total (a trimmed or partial file whose labels could be its own), unless the
    set is in :data:`VERIFIED_GAME_WIDE_RAW_SETS`. Round 16: (b) covers every whole-recording
    file read as game-wide (``combined.mp4``, ``combined_rotated.mp4`` too): a start-trimmed
    copy is refused the same way."""
    c = Path(str(clip))
    cv = (gjson or {}).get("combined_video")
    if basis.kind == "own_clip" and cv and Path(str(cv)).name.lower() == c.name.lower():
        raise SystemExit(
            f"{set_name}: its clip {c.name} is the game's configured whole recording, read as "
            "its own clip; its frames may be the game-wide ones. Refusing to guess"
        )
    if c.is_dir() or not is_game_recording_name(c) or basis.kind != "game":
        return
    if not basis.segments or any(sg.get("frames") is None for sg in basis.segments):
        return  # no declared segment counts: no second frame basis to mistake it for
    if set_name in VERIFIED_GAME_WIDE_RAW_SETS:
        return
    require_whole_recording(
        c,
        basis.segments,
        f"{set_name}: its clip {c.name}",
        "its labels may be on the clip's own frames. Refusing to guess (verify the strips "
        "and pin it in VERIFIED_GAME_WIDE_RAW_SETS)",
    )


def recording_frame_count(path, what: str = "") -> int:
    """The frames a recording holds: its container's count when it records one, else every
    video packet demuxed."""
    p = Path(str(path))
    with open_recording(p, p.parent, what or str(p)) as rc:
        v = rc.streams.video[0]
        n = int(v.frames or 0)
        if n <= 0:
            n = sum(1 for pk in rc.demux(v) if pk.pts is not None)
    return n


def require_whole_recording(
    path, segments: list[dict], what: str, why: str = ""
) -> None:
    """Refuse a single file standing in for game.json's segments (game-wide frames) unless it
    holds exactly the segments' frames (round 16): a start-trimmed or partial copy would put
    every game-wide index on another frame."""
    total = sum(int(s.get("frames") or 0) for s in segments)
    n = recording_frame_count(path, what)
    if n != total:
        raise SystemExit(
            f"{what} holds {n} frames but the game's segments total {total}; "
            f"{why or 'its frames are not the game-wide ones. Refusing to guess'}"
        )


def decode_rotation(explicit, gjson: dict, segments: list[dict]) -> int:
    """The display rotation to apply to the frames of ``segments``: the rotation belongs to
    the pixels decoded (round 16). game.json's segments take game.json's rotation, whatever
    the set's manifest says (its clip may be an upright combined_rotated.mp4). A set's own
    clip (a segment naming its own ``file``) takes the manifest's explicit value, 0 included,
    else game.json's; a file named ``combined_rotated.mp4`` is already upright and is never
    turned again."""
    own = [s for s in segments if s.get("file")]
    if any(str(s["file"]).lower() == "combined_rotated.mp4" for s in own):
        return 0
    if own and explicit is not None:
        return int(explicit)
    return int((gjson or {}).get("video_rotation") or 0)


def own_clip_segment(clip) -> dict:
    """A single clip (a trim, a corrected copy, any container) as one synthetic segment: its
    own file (``file``, never ``<stem>.mp4`` rebuilt from the name) and its own local frames.
    ``frames`` None: no declared count to check; strict decoding still refuses any wanted
    frame the clip does not hold (round 14)."""
    return {
        "seg": Path(str(clip)).stem,
        "file": Path(str(clip)).name,
        "global_offset": 0,
        "frames": None,
    }


def iter_frames_from_segments(
    game_dir,
    segments: list[dict],
    wanted_globals,
    vrot,
    *,
    hwaccel: bool = True,
    cluster_gap: int = 30,
    strict: bool = False,
    _check_count: bool = False,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(global_frame, bgr_ndarray)`` for ``wanted_globals`` in ascending global order, read
    from the raw per-segment clips (``<segment.seg>.mp4`` beside the combined video). A segment whose
    clip is missing or fails to decode is skipped with a message (its frames simply don't appear).

    ``strict``: after the last frame, raise if any wanted frame was NOT yielded (missing clip,
    decode error, frame past the clip end) — for automated chains, where a silently shorter
    dataset or eval is a wrong result, not a warning. It also refuses a segment whose clip
    holds another number of frames than game.json declares: frame f is the clip's f-th frame
    in presentation order, which names the declared frame only when the counts agree."""
    import av  # noqa: PLC0415

    game_dir = Path(game_dir)
    wanted = {int(g) for g in wanted_globals}
    if strict:
        got: set[int] = set()
        for g, img in iter_frames_from_segments(
            game_dir,
            segments,
            wanted,
            vrot,
            hwaccel=hwaccel,
            cluster_gap=cluster_gap,
            _check_count=True,
        ):
            got.add(g)
            yield g, img
        missing = wanted - got
        if missing:
            raise RuntimeError(
                f"{game_dir.name}: {len(missing)}/{len(wanted)} requested frames were not "
                f"decoded (e.g. {sorted(missing)[:5]}) — refusing a silently short result"
            )
        return
    for s in sorted(segments, key=lambda z: int(z["global_offset"])):
        lo = int(s["global_offset"])
        n_decl = s.get("frames")
        hi = lo + int(n_decl) if n_decl is not None else float("inf")
        local = {g - lo: g for g in wanted if lo <= g < hi}
        if not local:
            continue
        # the segment's own file when it names one (an own clip), else <seg>.mp4
        clip = game_dir / s.get("file", f"{s['seg']}.mp4")
        if clip.exists():
            require_in_game_dir(clip, game_dir, f"segment {s['seg']}")
        if not clip.exists():
            print(
                f"  segment {s['seg']}: raw clip missing, skipping {len(local)} frames",
                flush=True,
            )
            continue
        try:
            yield from _iter_one(
                av,
                str(clip),
                local,
                vrot,
                hwaccel,
                cluster_gap,
                int(n_decl) if _check_count and n_decl is not None else None,
            )
        except FrameCountMismatch:
            raise
        except Exception as e:  # noqa: BLE001 — corrupt/undecodable segment: isolate it
            print(
                f"  segment {s['seg']}: decode error ({type(e).__name__}: {e})",
                flush=True,
            )


def segment_frame_counts(game_dir, segments) -> dict[str, int | None]:
    """``{seg: frames}``: each raw clip's presentation-order frame count (packets with a PTS,
    the count strict decoding compares), by demuxing only -- no decode. None: clip missing."""
    import av  # noqa: PLC0415

    out: dict[str, int | None] = {}
    for s in segments:
        clip = Path(game_dir) / f"{s['seg']}.mp4"
        if not clip.exists():
            out[s["seg"]] = None
            continue
        require_in_game_dir(clip, game_dir, f"segment {s['seg']}")
        with av.open(str(clip)) as c:
            v = c.streams.video[0]
            out[s["seg"]] = sum(1 for p in c.demux(v) if p.pts is not None)
    return out


class FrameCountMismatch(RuntimeError):
    """A clip holds another number of frames than its segment declares (strict decoding)."""


def _iter_one(av, clip, local, vrot, hwaccel, cluster_gap, expect_n=None):
    from training.data_prep.warped_dataset import (  # noqa: PLC0415
        apply_display_rotation,
    )

    # presentation-order PTS: frame f (0-indexed, presentation order) has pts == pmap[f].
    c = av.open(clip)
    s = c.streams.video[0]
    pmap = sorted(p.pts for p in c.demux(s) if p.pts is not None)
    c.close()
    n = len(pmap)
    if expect_n is not None and n != expect_n:
        raise FrameCountMismatch(
            f"{Path(clip).name}: {n} frames in the clip, game.json declares {expect_n}"
        )
    pts_to_f = {p: i for i, p in enumerate(pmap)}

    _hw = None
    if hwaccel:
        try:
            _hw = av.codec.hwaccel.HWAccel(
                device_type="cuda", allow_software_fallback=True
            )
        except Exception:  # noqa: BLE001
            _hw = None
    c = av.open(clip, hwaccel=_hw) if _hw else av.open(clip)
    s = c.streams.video[0]
    if _hw is None:
        s.thread_type = "AUTO"

    wanted_f = sorted(f for f in local if 0 <= f < n)
    # cluster nearby frames so one seek + short forward-decode covers a whole band (t-2, t-1, t)
    clusters: list[list[int]] = []
    for f in wanted_f:
        if clusters and f - clusters[-1][-1] <= cluster_gap:
            clusters[-1].append(f)
        else:
            clusters.append([f])

    try:
        for cluster in clusters:
            want_pts = {pmap[f] for f in cluster}
            target_hi = pmap[cluster[-1]]
            c.seek(pmap[cluster[0]], stream=s, backward=True, any_frame=False)
            for fr in c.decode(s):
                if fr.pts is None:
                    continue
                if fr.pts in want_pts:
                    yield (
                        local[pts_to_f[fr.pts]],
                        apply_display_rotation(fr.to_ndarray(format="bgr24"), vrot),
                    )
                if fr.pts >= target_hi:
                    break
    finally:
        c.close()


def extract_frames_from_segments(
    game_dir,
    segments: list[dict],
    wanted_globals,
    vrot,
    *,
    hwaccel: bool = True,
    cluster_gap: int = 30,
) -> dict[int, np.ndarray]:
    """Dict form — holds every requested frame in memory. Use only for SMALL frame sets; for anything
    large, stream with ``iter_frames_from_segments`` instead (a 7680×2160 frame is ~50 MB)."""
    return dict(
        iter_frames_from_segments(
            game_dir,
            segments,
            wanted_globals,
            vrot,
            hwaccel=hwaccel,
            cluster_gap=cluster_gap,
        )
    )
