"""Independent truth must survive the product's native packet clock."""

import json
import shutil
from fractions import Fraction
from hashlib import sha256
from types import SimpleNamespace

import av
import numpy as np
import pytest

from training.cli.service_score_clock import (
    PacketClock,
    _bind_frames,
    _packet_clock,
    bind_service_clock,
)


@pytest.fixture(autouse=True)
def mock_file_system():  # noqa: PT004
    yield None


@pytest.fixture(autouse=True)
def mock_ffmpeg():  # noqa: PT004
    yield None


def _save(path, value):
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def _original(path, seed, gop=1):
    random = np.random.default_rng(seed)
    with av.open(str(path), "w") as media:
        stream = media.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.options = {"g": str(gop), "preset": "ultrafast"}
        for i in range(108):
            pixels = random.integers(0, 256, (48, 64, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = i
            media.mux(stream.encode(frame))
        media.mux(stream.encode())


def _remux_trim(files, path, first=4, after=212, *, omit=(), hidden=0):
    """Copy a packet range. `hidden` packets get a time before zero."""
    first += hidden
    options = {"avoid_negative_ts": "disabled"} if hidden else {}
    with av.open(str(path), "w", options=options) as output:
        for n, raw in enumerate(files):
            with av.open(str(raw)) as source:
                video = source.streams.video[0]
                if n == 0:
                    stream = output.add_stream_from_template(video)
                tick = int(Fraction(1, 20) / video.time_base)
                for i, packet in enumerate(source.demux(video)):
                    g = n * 108 + i
                    if packet.pts is None or g in omit:
                        continue
                    if not first - hidden <= g < after:
                        continue
                    offset = (n * 108 - first) * tick
                    packet.pts += offset
                    packet.dts += offset
                    packet.stream = stream
                    output.mux(packet)


@pytest.fixture
def completed_service(tmp_path):
    segments = tmp_path / "originals"
    segments.mkdir()
    paths = [segments / f"segment-{i}.mp4" for i in range(2)]
    for i, path in enumerate(paths):
        _original(path, i)
    trimmed, rendered = tmp_path / "trimmed.mp4", tmp_path / "tracked.mp4"
    _remux_trim(paths, trimmed)
    shutil.copyfile(trimmed, rendered)

    subject = "heat__2026.05.28_vs_Test_away"
    metadata, sample, labels = (
        tmp_path / name for name in ("game.json", "sample.json", "labels.json")
    )
    game_sha = _save(
        metadata,
        {
            "game_id": subject,
            "video_rotation": 0,
            "game_state": [
                {
                    "phase": "first_half",
                    "source": "human",
                    "start": [paths[0].stem, 4],
                    "end": [paths[0].stem, 106],
                },
                {
                    "phase": "second_half",
                    "source": "human",
                    "start": [paths[1].stem, 2],
                    "end": [paths[1].stem, 104],
                },
            ],
            "segments": [
                {
                    "seg": path.stem,
                    "global_offset": i * 108,
                    "frames": 108,
                    "w": 64,
                    "h": 48,
                }
                for i, path in enumerate(paths)
            ],
        },
    )
    input_and_output = {"input_path": str(trimmed), "output_path": str(rendered)}
    _save(tmp_path / "state.json", {"status": "pipeline_complete"})
    _save(
        tmp_path / "pipeline_state.json",
        {
            **input_and_output,
            "artifacts": input_and_output,
            "steps": [{"step_id": "render", "status": "complete"}],
        },
    )
    # Neither opening nor closing play has a mark at its canonical endpoint.
    marked = [*range(5, 105), *range(111, 211)]
    sample_rows = [
        {
            "frame_idx": g,
            "seg": paths[g // 108].stem,
            "f": g % 108,
            "seeded": False,
            "reason": "uniform",
        }
        for g in marked
    ]
    sample_doc = {
        "game_id": subject,
        "set": f"{subject}__render_gate_truth",
        "hint_source": "none",
        "full_frame": True,
        "src_w": 64,
        "src_h": 48,
        "n_frames": 200,
        "frames": sample_rows,
    }
    marks = [
        {
            "frame_idx": g,
            "source": "human",
            "action": "ball",
            "x": 11,
            "y": 10,
        }
        for g in marked
    ]
    marks[0] = {**marks[0], "action": "out_of_play", "x": None, "y": None}
    marks[-1] = {**marks[-1], "action": "not_visible", "x": None, "y": None}
    sample_sha, labels_sha = _save(sample, sample_doc), _save(labels, marks)

    def bind(sha=sample_sha, **media):
        return bind_service_clock(
            tmp_path,
            metadata,
            segments,
            sample,
            labels,
            game_sha256=game_sha,
            sample_sha256=sha,
            human_sha256=labels_sha,
            **media,
        )

    return SimpleNamespace(
        paths=paths,
        trimmed=trimmed,
        rendered=rendered,
        sample=sample,
        sample_doc=sample_doc,
        sample_rows=sample_rows,
        sample_sha=sample_sha,
        marked=marked,
        bind=bind,
    )


def test_finished_service_clock_keeps_all_200_marks_across_two_originals(
    completed_service,
):
    case = completed_service
    report = case.bind()
    assert [frame["g"] for frame in report["frames"]] == list(range(4, 212))
    assert report["frames"][104]["source_segment"] == case.paths[1].stem
    assert report["frames"][104]["source_frame"] == 0
    assert report["time_base"] == report["output_time_base"]
    assert report["output_origin_offset"] == [0, 1]
    assert report["halves"] == {"h1": [4, 106], "h2": [110, 212]}
    assert [label["g"] for label in report["labels"]] == case.marked
    assert report["labels"][0] == {"g": 5, "state": "out_of_play"}
    assert report["labels"][-1] == {"g": 210, "state": "not_visible"}

    for first, after in ((5, 212), (4, 211)):
        assert all(first <= g < after for g in case.marked)
        _remux_trim(case.paths, case.trimmed, first, after)
        shutil.copyfile(case.trimmed, case.rendered)
        with pytest.raises(ValueError, match="canonical reviewed active-play ranges"):
            case.bind()

    _remux_trim(case.paths, case.trimmed)
    shutil.copyfile(case.trimmed, case.rendered)
    case.sample_rows[24]["f"] += 1
    wrong_sha = _save(case.sample, case.sample_doc)
    with pytest.raises(ValueError, match="digest mismatch"):
        case.bind()
    with pytest.raises(ValueError, match="unmapped independent label"):
        case.bind(wrong_sha)


def test_portable_media_keeps_original_service_manifest_and_state(
    completed_service, tmp_path
):
    case = completed_service
    # Distinguish the rendered container digest from the input while retaining PTS.
    with case.rendered.open("ab") as file:
        file.write(b"\x00\x00\x00\x08free")
    expected = case.bind()
    manifest_path = tmp_path / "pipeline_state.json"
    state_path = tmp_path / "state.json"
    manifest, state = manifest_path.read_bytes(), state_path.read_bytes()

    offline = tmp_path / "offline"
    offline.mkdir()
    input_copy = case.trimmed.rename(offline / "local-input.mp4")
    output_copy = case.rendered.rename(offline / "local-output.mp4")
    assert not case.trimmed.exists() and not case.rendered.exists()
    pins = {
        "input_video": input_copy,
        "output_video": output_copy,
        "input_sha256": expected["input_sha256"],
        "output_sha256": expected["output_sha256"],
    }
    assert case.bind(**pins) == expected
    assert manifest_path.read_bytes() == manifest
    assert state_path.read_bytes() == state

    for missing in pins:
        with pytest.raises(ValueError, match="together"):
            case.bind(**{key: value for key, value in pins.items() if key != missing})
    with pytest.raises(ValueError, match="64 hexadecimal digits"):
        case.bind(**(pins | {"input_sha256": "bogus"}))

    for path in (input_copy, output_copy):
        original = path.read_bytes()
        with path.open("ab") as file:
            file.write(b"\x00\x00\x00\x08free")
        with pytest.raises(
            ValueError, match="Media SHA-256 differs from the render receipt"
        ):
            case.bind(**pins)
        path.write_bytes(original)

    alias = offline / "same-input-file.mp4"
    alias.hardlink_to(input_copy)
    with pytest.raises(ValueError, match="distinct media files"):
        case.bind(**(pins | {"output_video": alias}))

    invalid = json.loads(manifest)
    invalid["artifacts"]["input_path"] = str(tmp_path / "rewritten.mp4")
    _save(manifest_path, invalid)
    with pytest.raises(ValueError, match="rewritten video input"):
        case.bind(**pins)

    invalid = json.loads(manifest)
    parent_alias = str(tmp_path / "unused" / ".." / case.trimmed.name)
    invalid["output_path"] = parent_alias
    invalid["artifacts"]["output_path"] = parent_alias
    _save(manifest_path, invalid)
    with pytest.raises(ValueError, match="requires normalized paths"):
        case.bind(**pins)

    invalid = json.loads(manifest)
    invalid["artifacts"]["output_path"] = str(tmp_path / "wrong-output.mp4")
    _save(manifest_path, invalid)
    with pytest.raises(ValueError, match="output identity is invalid"):
        case.bind(**pins)


def test_verified_decode_gaps_may_only_omit_packets_outside_the_match(
    completed_service, tmp_path
):
    case = completed_service
    _remux_trim(case.paths, case.trimmed, first=0, after=216)
    motion_path = tmp_path / "render-motion.json"
    manifest_path = tmp_path / "pipeline_state.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["artifacts"]["render_motion_path"] = str(motion_path)
    manifest["steps"].insert(0, {"step_id": "motion_analysis", "status": "complete"})
    _save(manifest_path, manifest)

    original = _packet_clock(case.trimmed, original=True)

    def write_motion(omissions, **changes):
        return _save(
            motion_path,
            {
                "format": "render_motion/1",
                "input_sha256": original.digest,
                "source_size": original.size,
                "time_base": [
                    original.time_base.numerator,
                    original.time_base.denominator,
                ],
                "safe_inset": [0, 0],
                "frames": [
                    {"pts": pts, "sampling_affine": [[1, 0, 0], [0, 1, 0]]}
                    for g, (pts, _) in enumerate(original.packets)
                    if g not in omissions
                ],
                **changes,
            },
        )

    _remux_trim(case.paths, case.rendered, first=0, after=216, omit=(1, 2))
    motion_sha = write_motion((1, 2))
    with pytest.raises(ValueError, match="native video frame count"):
        case.bind()
    with pytest.raises(ValueError, match="digest mismatch"):
        case.bind(render_motion=motion_path, render_motion_sha256="a" * 64)
    copied_motion = tmp_path / "unregistered" / motion_path.name
    copied_motion.parent.mkdir()
    shutil.copyfile(motion_path, copied_motion)
    with pytest.raises(ValueError, match="Motion artifact path differs"):
        case.bind(render_motion=copied_motion, render_motion_sha256=motion_sha)
    report = case.bind(render_motion=motion_path, render_motion_sha256=motion_sha)
    assert [row["g"] for row in report["frames"]] == [0, *range(3, 216)]
    assert [row["g"] for row in report["labels"]] == case.marked
    provenance = report["decoded_clock"]
    assert provenance["render_motion_sha256"] == motion_sha
    assert [row["g"] for row in provenance["omitted_nonplay_packets"]] == [1, 2]

    with pytest.raises(ValueError, match="together"):
        case.bind(render_motion=motion_path)
    # An archived render keeps its media and motion away from their recorded paths.
    pins = {
        "input_video": case.trimmed.rename(copied_motion.parent / "input.mp4"),
        "output_video": case.rendered.rename(copied_motion.parent / "output.mp4"),
        "input_sha256": report["input_sha256"],
        "output_sha256": report["output_sha256"],
        "render_motion_sha256": motion_sha,
    }
    assert case.bind(render_motion=copied_motion, **pins) == report
    renamed = shutil.copyfile(copied_motion, copied_motion.with_name("other.json"))
    with pytest.raises(ValueError, match="Motion artifact name differs"):
        case.bind(render_motion=renamed, **pins)
    pins["input_video"].rename(case.trimmed)
    pins["output_video"].rename(case.rendered)

    for changes in (
        {"input_sha256": "b" * 64},
        {"source_size": [66, 48]},
        {"time_base": [1, 7]},
    ):
        motion_sha = write_motion((1, 2), **changes)
        with pytest.raises(ValueError, match="differs from the verified native input"):
            case.bind(render_motion=motion_path, render_motion_sha256=motion_sha)
    # Replace a frame with a time no packet has, leaving the count unchanged.
    write_motion((1, 2))
    motion = json.loads(motion_path.read_bytes())
    motion["frames"][1]["pts"] -= 1
    with pytest.raises(ValueError, match="does not match the native input packet"):
        case.bind(
            render_motion=motion_path, render_motion_sha256=_save(motion_path, motion)
        )

    # 4, 110 and 211 are unmarked frames at the edges of play. 108 is halftime.
    for frame in (4, 108, 110, 211):
        _remux_trim(case.paths, case.rendered, first=0, after=216, omit=(1, frame))
        motion_sha = write_motion((1, frame))
        with pytest.raises(
            ValueError, match=f"within the reviewed match at frame {frame}"
        ):
            case.bind(render_motion=motion_path, render_motion_sha256=motion_sha)

    # A shifted origin would make dropping either endpoint look equivalent.
    _remux_trim(case.paths, case.rendered, first=0, after=215)
    for frame in (0, 215):
        with pytest.raises(ValueError, match="retain both input clock endpoints"):
            case.bind(
                render_motion=motion_path, render_motion_sha256=write_motion((frame,))
            )

    motion_sha = write_motion((1, 2))
    manifest["steps"][0]["status"] = "failed"
    _save(manifest_path, manifest)
    with pytest.raises(ValueError, match="no completed native motion artifact"):
        case.bind(render_motion=motion_path, render_motion_sha256=motion_sha)


def test_hidden_leading_packets_are_not_part_of_the_decoded_clock(
    completed_service, tmp_path
):
    """A lossless trim can keep packets before zero that a player never shows."""
    case = completed_service
    # Later pictures in the group need the hidden ones, so a demuxer returns them.
    for i, path in enumerate(case.paths):
        _original(path, i, gop=4)
    _remux_trim(case.paths, case.trimmed, first=0, after=216, hidden=2)
    _remux_trim(case.paths, case.rendered, first=2, after=216)
    with av.open(str(case.trimmed)) as media:
        tick = media.streams.video[0].time_base
        decoded = [frame.pts for frame in media.decode(video=0)]
    assert len(_packet_clock(case.trimmed, original=True).packets) == 216
    assert len(decoded) == 214

    expected = case.bind()
    motion_path = tmp_path / "render-motion.json"
    motion_sha = _save(
        motion_path,
        {
            "format": "render_motion/1",
            "input_sha256": expected["input_sha256"],
            "source_size": [64, 48],
            "time_base": [tick.numerator, tick.denominator],
            "safe_inset": [0, 0],
            "frames": [
                {"pts": pts, "sampling_affine": [[1, 0, 0], [0, 1, 0]]}
                for pts in decoded
            ],
        },
    )
    manifest_path = tmp_path / "pipeline_state.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["artifacts"]["render_motion_path"] = str(motion_path)
    manifest["steps"].insert(0, {"step_id": "motion_analysis", "status": "complete"})
    _save(manifest_path, manifest)
    report = case.bind(render_motion=motion_path, render_motion_sha256=motion_sha)
    assert [row["g"] for row in report["frames"]] == list(range(2, 216))
    assert report["decoded_clock"]["omitted_nonplay_packets"] == []
    assert report["frames"] == expected["frames"]
    assert report["labels"] == expected["labels"]


def _clock(pts, contents):
    return PacketClock(
        "digest", (64, 48), Fraction(1, 1000), list(zip(pts, contents, strict=True))
    )


def test_output_must_keep_a_constant_rational_pts_offset():
    originals = {
        g: ("raw", g, g * 50, Fraction(1, 1000), f"packet-{g}") for g in range(3)
    }
    content = [f"packet-{g}" for g in range(3)]
    trimmed = _clock([0, 50, 100], content)
    output = _clock([20, 70, 120], content)
    frames, origin, omitted = _bind_frames(originals, trimmed, output)
    assert not omitted
    assert origin == Fraction(1, 50)
    assert [frame["output_pts"] for frame in frames] == [20, 70, 120]
    with pytest.raises(ValueError, match="changed presentation timing"):
        _bind_frames(originals, trimmed, _clock([20, 69, 120], content))
    with pytest.raises(ValueError, match="changed camera cadence"):
        _bind_frames(
            originals, _clock([0, 45, 100], content), _clock([20, 65, 120], content)
        )


def test_packet_identity_refuses_a_drop_or_two_possible_sources():
    originals = {
        g: ("raw", g, g * 50, Fraction(1, 1000), c) for g, c in enumerate("abcabc")
    }
    ambiguous = _clock([0, 50, 100], "abc")
    with pytest.raises(ValueError, match="ambiguous original packet identity"):
        _bind_frames(originals, ambiguous, ambiguous)
    lost = _clock([0, 100], "ac")
    with pytest.raises(
        ValueError, match="does not match a contiguous original packet span"
    ):
        _bind_frames(originals, lost, lost)
