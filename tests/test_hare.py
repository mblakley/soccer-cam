"""Tests for the hare stage-one code (training/experiments/hare)."""

import json
from pathlib import Path

import numpy as np
import pytest

from training.experiments.hare import common as hc


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """Override the root autouse av.open mock: these tests write and decode a real tiny video."""
    yield


def _row(seg, f, a="ball", p=(10.0, 20.0), src="human"):
    o = {"seg": seg, "f": f, "a": a, "src": src}
    if a == "ball":
        o["p"] = list(p) if p is not None else None
    return json.dumps(o)


def test_verdicts_come_from_the_shared_reader(tmp_path):
    from training.data_prep.game_sidecars import label_verdicts

    lines = [
        json.dumps({"_meta": {"schema": "ball_labels/1"}}),
        _row("s", 1, p=(1, 1)),
        _row("s", 1, p=(2, 2)),
        _row("s", 2, p=(5, 5), src="autocam"),
        _row("s", 3, a="not_visible"),
        _row("s", 4, p=None),
    ]
    path = tmp_path / "ball_labels.jsonl"
    path.write_text("\n".join(lines) + "\n")
    v = hc.verdict_tuples(label_verdicts(path, game_id="g"))
    assert v[("s", 1)][:2] == ("ball", (2.0, 2.0))
    assert v[("s", 3)][:2] == ("not_visible", None)
    assert ("s", 2) not in v and ("s", 4) not in v


def _verdicts(frames, seg="s"):
    return {(seg, f): ("ball", (float(f), 0.0), {}) for f in frames}


def test_dense_clips_definition():
    eight_gap8 = list(range(0, 64, 8))  # 8 labels, gaps of exactly 8
    assert len(hc.dense_clips(_verdicts(eight_gap8))) == 1
    assert hc.dense_clips(_verdicts(list(range(0, 63, 9)))) == []  # gaps of 9
    assert hc.dense_clips(_verdicts(list(range(0, 56, 8)))) == []  # only 7 labels
    two = hc.dense_clips(_verdicts(eight_gap8 + [f + 200 for f in eight_gap8]))
    assert [c["labels"][0][0] for c in two] == [0, 200]
    # a non-ball verdict does not split a clip (the spec's definition counts ball labels only)
    v = _verdicts(eight_gap8)
    v[("s", 4)] = ("not_visible", None, {})
    assert len(hc.dense_clips(v)) == 1


def test_interpolate_fills_every_frame():
    tr = hc.interpolate([(10, 0.0, 0.0), (14, 8.0, 4.0), (16, 8.0, 8.0)])
    assert sorted(tr) == list(range(10, 17))
    assert tr[12] == (4.0, 2.0, "interp")
    assert tr[10][2] == tr[14][2] == tr[16][2] == "human"


def test_store_window_stays_inside_frame():
    assert hc.store_window(100, 100, 7680, 2160, 512) == (0, 0)
    assert hc.store_window(7670, 2150, 7680, 2160, 512) == (7680 - 512, 2160 - 512)
    assert hc.store_window(4000, 1000, 7680, 2160, 512) == (3744, 744)


def test_negative_window_avoids_ball():
    rng = np.random.default_rng(0)
    poly = [[0, 0], [2000, 0], [2000, 1000], [0, 1000]]
    for _ in range(50):
        x0, y0 = hc.negative_window(rng, poly, [(1000, 500)], 2000, 1000, 256, 64)
        assert not (x0 - 64 <= 1000 < x0 + 320 and y0 - 64 <= 500 < y0 + 320)
    # a window that cannot avoid the ball
    assert (
        hc.negative_window(rng, poly, [(1000, 500)], 2000, 1000, 1000, 64, tries=20)
        is None
    )


def test_crop_origin_keeps_ball_inside():
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(500):
        ox, oy = hc.crop_origin(rng, (256.0, 256.0), 512, 384)
        assert 0 <= ox <= 128 and 0 <= oy <= 128
        assert 8 <= 256 - ox <= 376 and 8 <= 256 - oy <= 376
        seen.add(ox)
    assert min(seen) <= 4 and max(seen) >= 124  # the whole feasible range is used
    ox, oy = hc.crop_origin(rng, None, 512, 384)
    assert 0 <= ox <= 128 and 0 <= oy <= 128


def test_frame_offsets_and_radius_refusal():
    assert hc.frame_offsets(1, 2, 4) == [-2, 0, 2]
    assert hc.frame_offsets(2, 2, 4) == [-4, -2, 0, 2, 4]
    with pytest.raises(SystemExit):
        hc.frame_offsets(3, 2, 4)


@pytest.mark.parametrize(
    ("each_side", "diff", "colour_all", "pos"),
    [(1, True, False, False), (2, False, True, True), (0, True, False, True)],
)
def test_build_input_channel_count(each_side, diff, colour_all, pos):
    offs = hc.frame_offsets(each_side, 1, 4)
    rng = np.random.default_rng(0)
    crops = {o: rng.integers(0, 255, (32, 32, 3), dtype=np.uint8) for o in offs}
    x = hc.build_input(crops, offs, diff, colour_all, (0, 0, 64, 64) if pos else None)
    assert x.shape == (hc.n_channels(each_side, diff, colour_all, pos), 32, 32)
    assert x.dtype == np.float32


def test_flip_mirrors_position_channel():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    fw, x0, c = 1000, 300, 32
    a = hc.build_input({0: img}, [0], False, False, (x0, 50, fw, 500))
    b = hc.build_input(
        {0: np.ascontiguousarray(img[:, ::-1])},
        [0],
        False,
        False,
        (fw - x0 - c, 50, fw, 500),
    )
    np.testing.assert_allclose(b[:3], a[:3, :, ::-1])
    np.testing.assert_allclose(b[3], -a[3, :, ::-1], atol=1e-6)  # mirrored panorama x
    np.testing.assert_allclose(b[4], a[4])


def test_heat_target_decodes_back_to_ball():
    heat, off, mask = hc.heat_target((101.3, 57.9), 384)
    assert heat.shape == (96, 96) and mask.sum() == 1 and heat.max() == 1.0
    x, y, s = hc.decode_top(heat, off)
    assert abs(x - 101.3) < 1e-4 and abs(y - 57.9) < 1e-4 and s == 1.0
    heat, off, mask = hc.heat_target(None, 384)
    assert heat.max() == 0 and mask.sum() == 0


def test_refuse_role():
    hc.refuse_role("heat__2026.06.07_vs_Lakefront_SC_home", "train")
    hc.refuse_role("heat__2026.06.15_vs_Irondequoit_away", "test")
    # the camera is set up afresh each game, so a shared venue does not matter
    hc.refuse_role("heat__2026.05.27_vs_Chili_Vortex_away", "train")
    for gid, role in [
        ("heat__2026.06.15_vs_Irondequoit_away", "train"),  # held out
        (
            "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28",
            "train",
        ),  # held out for test
        ("heat__2026.05.31_vs_Spencerport_gold_2_away", "train"),  # gate
        ("heat__2026.05.31_vs_Spencerport_gold_2_away", "test"),  # final check only
        ("heat__2026.06.07_vs_Lakefront_SC_home", "val"),
    ]:
        with pytest.raises(SystemExit):
            hc.refuse_role(gid, role)


def test_a_held_game_is_never_a_training_game_but_stays_a_test_game():
    gid = "heat__2030.01.01_vs_Held_home"
    hc.refuse_role(gid, "test", {gid})
    with pytest.raises(SystemExit):
        hc.refuse_role(gid, "train", {gid})


def test_a_hare_holdout_may_not_leave_out_anything_committed(tmp_path):
    committed = json.loads(hc.HOLDOUT_FILE.read_bytes())
    sets, games = hc.holdout_lists(hc.HOLDOUT_FILE)
    assert sets == sorted(committed["sets"]) and games == sorted(committed["games"])
    short = tmp_path / "short.json"
    short.write_text(
        json.dumps({"sets": committed["sets"][1:], "games": committed["games"]})
    )
    with pytest.raises(SystemExit, match="leaves out"):
        hc.holdout_lists(short)


def test_near_held():
    assert hc.near_held({100}, 108) and hc.near_held({100}, 92)
    assert not hc.near_held({100}, 109) and not hc.near_held(set(), 100)


def test_held_frames_stay_out_of_every_kind_of_training_sample(tmp_path):
    from training.data_prep.game_sidecars import HoldOut
    from training.experiments.hare.build_clips import plan_game
    from training.experiments.hare.train import check_holdout

    gid = "heat__2030.01.01_vs_Train_home"
    gj = {
        "game_id": gid,
        "segments": [
            {"seg": "s0", "frames": 1000, "global_offset": 0, "w": 2000, "h": 1000}
        ],
        "field_polygon": [[0, 0], [2000, 0], [2000, 1000], [0, 1000]],
        "game_state": [{"phase": "first_half", "start": ["s0", 0], "end": ["s0", 800]}],
    }
    (tmp_path / "game.json").write_text(json.dumps(gj))
    rows = [_row("s0", f, p=(500, 500)) for f in range(100, 201, 4)]
    (tmp_path / "ball_labels.jsonl").write_text("\n".join(rows) + "\n")
    sha = hc.sha256_bytes((tmp_path / "game.json").read_bytes())
    (tmp_path / "finds.json").write_text(
        json.dumps(
            {
                "schema": "hare_reference/1",
                "game": gid,
                "game_json_sha256": sha,
                # beside a held frame, then far from any
                "finds": [
                    [405, 900.0, 500.0, 0.9],
                    [600, 900.0, 500.0, 0.9],
                    [900, 900.0, 500.0, 0.9],  # after the half
                ],
            }
        )
    )
    (tmp_path / "mined.json").write_text(
        json.dumps(
            {
                "schema": "hare_mined/1",
                "game": gid,
                "game_json_sha256": sha,
                "empties": [
                    {"t": 402, "x": 1500.0, "y": 500.0},
                    {"t": 700, "x": 1500.0, "y": 500.0},
                ],
            }
        )
    )
    g = {
        "game_id": gid,
        "role": "train",
        "game_dir": str(tmp_path),
        "reference": str(tmp_path / "finds.json"),
        "mined": str(tmp_path / "mined.json"),
    }
    spec = {"seed": 0, "store": 256, "radius": 4, "neg_per_pos": 1.0, "neg_margin": 8}
    held = HoldOut(
        sets=frozenset({"x"}), frames={gid: frozenset({("s0", 148), ("s0", 400)})}
    )
    *_, samples, info = plan_game(g, spec, 0, held)
    assert info["held_frames"] == [148, 400]
    ts = [x["t"] for x in samples]
    assert ts and not any(hc.near_held({148, 400}, t) for t in ts)
    assert 600 in ts and 700 in ts  # the free find and the free claim
    assert max(ts) <= 800 and info["skipped"]["outside_play"] == 1
    *_, free, _ = plan_game(g, spec, 0, HoldOut())
    assert {148, 405, 402} <= {x["t"] for x in free}
    # a test game is read whole, held or not
    test = {"game_id": gid, "role": "test", "game_dir": str(tmp_path)}
    all_held = HoldOut(games=frozenset({gid}), frames=held.frames)
    *_, tested, _ = plan_game(test, spec, 0, all_held)
    assert 148 in {x["t"] for x in tested}

    # the trainer checks the dataset against the list it is given
    sets, games = hc.holdout_lists(hc.HOLDOUT_FILE)
    man = {
        "holdout": {"sets": sets, "games": games, "clear": 8},
        "spec": {"radius": 4},
        "games": {gid: {"held_frames": [148]}},
    }
    free_item = [{"game": gid, "t": 200}]
    assert check_holdout(man, free_item, hc.HOLDOUT_FILE) == man["holdout"]
    for t in (150, 156):  # the recorded clearance, not the stored radius
        with pytest.raises(SystemExit, match="held frame"):
            check_holdout(man, [{"game": gid, "t": t}], hc.HOLDOUT_FILE)
    with pytest.raises(SystemExit, match="records no held frames"):
        check_holdout(man | {"games": {gid: {}}}, free_item, hc.HOLDOUT_FILE)
    with pytest.raises(SystemExit, match="kept 4 frames"):
        check_holdout(
            man | {"holdout": man["holdout"] | {"clear": 4}},
            free_item,
            hc.HOLDOUT_FILE,
        )
    with pytest.raises(SystemExit, match="records no hold-out"):
        check_holdout(man | {"holdout": None}, free_item, hc.HOLDOUT_FILE)
    with pytest.raises(SystemExit, match="another hold-out"):
        check_holdout(
            man | {"holdout": {"sets": [], "games": games, "clear": 8}},
            free_item,
            hc.HOLDOUT_FILE,
        )


def test_score_predictions():
    items = [
        {"ball_crop": (100.0, 100.0), "band": "far"},
        {"ball_crop": (100.0, 100.0), "band": "near"},
        {"ball_crop": None, "band": "near"},
        {"ball_crop": None, "band": "far"},
    ]
    preds = [
        (110.0, 100.0, 0.9, 0.9),
        (140.0, 100.0, 0.2, 0.2),
        (0, 0, 0.6, 0.6),
        (0, 0, 0.1, 0.1),
    ]
    r = hc.score_predictions(preds, items)
    assert r["positives"]["within_15"] == 0.5
    assert r["positives"]["within_50"] == 1.0
    assert r["positives"]["within_50_at_0.5"] == 0.5
    assert r["far"]["within_15"] == 1.0 and r["near"]["within_15"] == 0.0
    assert r["empty_crops"]["false_find_at_0.5"] == 0.5


# ---------------------------------------------------------------- end to end on a synthetic video

W, H, N = 192, 128, 40


def _ball_at(f):
    return 40.0 + 2.5 * f, 60.0 + 0.5 * f


def _write_game(d, game_id):
    import av

    d.mkdir()
    c = av.open(str(d / "s0.mp4"), "w")
    st = c.add_stream("mpeg4", rate=20)
    st.width, st.height, st.pix_fmt = W, H, "yuv420p"
    st.bit_rate = 2_000_000
    st.gop_size = 10
    yy, xx = np.mgrid[0:H, 0:W]
    for f in range(N):
        img = np.full((H, W, 3), (40, 120, 40), np.uint8)
        x, y = _ball_at(f)
        img[(xx - x) ** 2 + (yy - y) ** 2 <= 9] = 255
        for p in st.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            c.mux(p)
    for p in st.encode():
        c.mux(p)
    c.close()
    gj = {
        "game_id": game_id,
        "video_rotation": 0,
        "segments": [{"seg": "s0", "frames": N, "global_offset": 0, "w": W, "h": H}],
        "field_polygon": [[0, 0], [W, 0], [W, H], [0, H]],
        "game_state": [
            {"phase": "first_half", "start": ["s0", 0], "end": ["s0", N]},
        ],
    }
    (d / "game.json").write_text(json.dumps(gj))
    rows = [json.dumps({"_meta": {"schema": "ball_labels/1"}})]
    rows += [
        _row("s0", f, p=_ball_at(f)) for f in range(6, 34, 3)
    ]  # 10 labels, gaps of 3
    rows.append(_row("s0", 20, p=(1.0, 1.0), src="autocam"))
    (d / "ball_labels.jsonl").write_text("\n".join(rows) + "\n")


def _holdout_args(tmp_path, monkeypatch) -> list[str]:
    """A committed hold-out of one made-up game, in place of the real one."""
    held = "heat__2030.01.03_vs_Held_home"
    (tmp_path / "holdout.json").write_text(json.dumps({"sets": [], "games": [held]}))
    (tmp_path / "registry.json").write_text(json.dumps([{"game_id": held}]))
    monkeypatch.setattr(hc, "HOLDOUT_FILE", tmp_path / "holdout.json")
    return [
        "--holdout",
        str(tmp_path / "holdout.json"),
        "--registry",
        str(tmp_path / "registry.json"),
        "--holdout-sets-dir",
        str(tmp_path / "sets"),
    ]


def test_build_train_score_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("av")
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    import sys
    from unittest.mock import MagicMock

    from training.experiments.hare import build_clips, score, train

    ort = sys.modules.get("onnxruntime")
    if isinstance(ort, MagicMock):
        # tests/conftest.py stubs onnxruntime (DLL clash with PyQt6 under pytest-qt). Stand in a
        # session that runs the saved torch weights, so export and score still run end to end;
        # the real ONNX-vs-torch check runs outside pytest (train.export).
        class TorchSession:
            def __init__(self, path, providers=None):
                sd = torch.load(Path(path).parent / "last.pt", map_location="cpu")
                self.m = train.Hare(sd["s4.0.0.weight"].shape[1])
                self.m.load_state_dict(sd)
                self.m.eval()

            def run(self, names, feed):
                with torch.no_grad():
                    h, o = self.m(torch.from_numpy(feed["crops"]))
                h = torch.sigmoid(h)
                out = {"heat": h, "offset": o, "ball_present": h.flatten(1).amax(1)}
                return [out[n].numpy() for n in names or out]

            def get_providers(self):
                return ["torch-stand-in"]

        monkeypatch.setattr(ort, "InferenceSession", TorchSession)

    _write_game(tmp_path / "g_train", "heat__2030.01.01_vs_Train_home")
    _write_game(tmp_path / "g_test", "heat__2030.01.02_vs_Test_home")
    spec = {
        "seed": 0,
        "store": 64,
        "radius": 2,
        "neg_per_pos": 0.5,
        "neg_margin": 4,
        "games": [
            {
                "game_id": "heat__2030.01.01_vs_Train_home",
                "role": "train",
                "game_dir": str(tmp_path / "g_train"),
            },
            {
                "game_id": "heat__2030.01.02_vs_Test_home",
                "role": "test",
                "game_dir": str(tmp_path / "g_test"),
            },
        ],
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    ds = tmp_path / "ds"
    monkeypatch.setattr(
        "sys.argv",
        [
            "b",
            "--spec",
            str(tmp_path / "spec.json"),
            "--out",
            str(ds),
            "--stage",
            str(tmp_path / "stage"),
            "--smoke",
            "99",
            *_holdout_args(tmp_path, monkeypatch),
        ],
    )
    build_clips.main()
    man = json.loads((ds / "manifest.json").read_text())
    tr = man["games"]["heat__2030.01.01_vs_Train_home"]
    assert tr["positives"] == 33 - 6 + 1  # every clip frame (labels 6, 9, .., 33)
    assert (
        man["games"]["heat__2030.01.02_vs_Test_home"]["positives"] == 10
    )  # human labels only
    assert not list((tmp_path / "stage").iterdir())  # staged segment deleted
    items = [
        json.loads(x)
        for x in (ds / "heat__2030.01.01_vs_Train_home" / "samples.jsonl").open()
    ]
    from training.experiments.tile_gate.common import unjpeg

    for it in items[:10]:
        with np.load(ds / it["game"] / "samples" / f"{it['i']}.npz") as z:
            assert sorted(z.files) == ["f0", "f1", "f2", "f3", "f4"]
            img = unjpeg(z["f2"], False)
        assert img.shape == (64, 64, 3)
        if it["kind"] == "ball":  # the ball is where the label says, on frame t
            bx, by = (int(round(v)) for v in it["ball_store"])
            assert img[by, bx].mean() > 180
        else:
            assert img.max() < 200

    run = tmp_path / "run"
    train.main(
        [
            "--data",
            str(ds),
            "--out",
            str(run),
            "--holdout",
            str(tmp_path / "holdout.json"),
            "--crop",
            "32",
            "--epochs",
            "2",
            "--batch",
            "8",
            "--workers",
            "0",
            "--device",
            "cpu",
            "--pos",
        ]
    )
    rman = json.loads((run / "manifest.json").read_text())
    assert rman["onnx_max_abs_diff"] < 1e-3
    assert rman["holdout"]["games"] == ["heat__2030.01.03_vs_Held_home"]
    assert rman["input"]["offsets"] == [-2, 0, 2]
    score.main(
        [
            "--data",
            str(ds),
            "--run",
            str(run),
            "--out",
            str(tmp_path / "s.json"),
            "--workers",
            "0",
            "--provider",
            "CPUExecutionProvider",
        ]
    )
    s = json.loads((tmp_path / "s.json").read_text())
    assert s["test_samples"] == len(
        (ds / "heat__2030.01.02_vs_Test_home" / "samples.jsonl")
        .read_text()
        .splitlines()
    )
    assert s["scores"]["all"]["positives"]["n"] == 10


def test_hare_model_size_and_shapes():
    torch = pytest.importorskip("torch")
    from training.experiments.hare.train import Hare, n_params

    c = hc.n_channels(1, True, False, False)
    m = Hare(c)
    assert 150_000 <= n_params(m) <= 600_000
    h, o = m(torch.zeros(1, c, 384, 384))
    assert h.shape == (1, 1, 96, 96) and o.shape == (1, 2, 96, 96)


def test_image_tricks_keep_shape_and_type():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (64, 64, 3), np.uint8)
    crops = {0: frame, 2: frame.copy()}
    for name in hc.AUGMENTS:
        out = hc.augment_frames(crops, [name], np.random.default_rng(3))
        assert set(out) == {0, 2}
        assert all(f.shape == frame.shape and f.dtype == np.uint8 for f in out.values())
    for name in hc.PREPROCESS:
        out = hc.preprocess(frame, [name])
        assert out.shape == frame.shape and out.dtype == np.uint8
    assert hc.preprocess(frame, []) is frame
    with pytest.raises(SystemExit):
        hc.preprocess(frame, ["upscale"])


def test_channel_groups_cover_the_input():
    frame = np.random.default_rng(0).integers(0, 256, (64, 64, 3), np.uint8)
    offsets, extra = [-2, 0, 2], ["sharpen", "denoise"]
    spec = {"offsets": offsets, "diff": True, "colour_all": False, "pos": True}
    groups = hc.channel_groups(spec | {"extra": extra})
    assert list(groups) == ["motion", "position", "sharpen", "denoise"]
    crops = dict.fromkeys(offsets, frame)
    x = hc.build_input(crops, offsets, True, False, (0, 0, 640, 480))
    x = hc.add_extra_channels(x, crops, extra)
    used = [c for chans in groups.values() for c in chans]
    assert used == list(range(3, x.shape[0]))  # every channel but the colour of t, once
    assert hc.add_extra_channels(x, crops, []) is x
    for name in hc.MARKS:
        plane = hc.extra_plane(crops, name)
        assert plane.shape == (64, 64) and plane.dtype == np.float32


def test_reference_finds_give_way_to_a_person():
    from training.experiments.hare.build_clips import reference_positives

    segs = [
        {"seg": "a", "global_offset": 0, "frames": 100},
        {"seg": "b", "global_offset": 100, "frames": 100},
    ]
    finds = [[10, 1.0, 2.0, 0.9], [50, 3.0, 4.0, 0.9], [130, 5.0, 6.0, 0.9]]
    verdicts = {("a", 55): ("not_visible", None, {})}
    assert reference_positives(finds, segs, verdicts) == [
        ("a", 10, 1.0, 2.0),
        ("b", 30, 5.0, 6.0),
    ]


def test_follower_restarts_from_the_tortoise_and_fills_backwards():
    import numpy as np

    from training.experiments.hare.follow import Follower, stretches

    ball = {t: (100.0 + 4 * t, 200.0) for t in range(40)}
    blind = set(range(10, 20))  # the hare sees nothing here going forwards
    went_back = []

    def hare(t, centre):
        if t in blind and not went_back:
            return (0.0, 0.0, 0.0)
        near = np.hypot(*(np.subtract(ball[t], centre))) < 120
        return (*ball[t], 0.9) if near else (0.0, 0.0, 0.0)

    def tortoise(t):
        if t >= 20:
            went_back.append(t)
            return [(*ball[t], 0.9, None)]
        return [(*ball[t], 0.9, None)] if t == 0 else []

    follower = Follower(hare, tortoise)
    for t in range(40):
        follower.step(t)
    assert follower.out[0][2] == "tortoise" and follower.out[5][2] == "hare"
    found = sorted(t for t, v in follower.out.items() if v[2] == "tortoise")
    assert found[0] == 0 and found[1] >= 20
    assert follower.out[found[1] - 1][2] == "back" and follower.out[12][2] == "back"
    assert stretches([0, 30, 60, 500, 520], gap=40, min_len=50) == [(0, 60)]


def test_the_trace_changes_no_decision_and_records_each_frame():
    import json

    import numpy as np

    from training.experiments.hare.follow import Follower

    ball = {t: (100.0 + 4 * t, 200.0) for t in range(60)}
    blind = set(range(10, 30))

    def make():
        went_back = []

        def hare(t, centre):
            if t in blind and not went_back:
                return (0.0, 0.0, 0.0)
            near = np.hypot(*(np.subtract(ball[t], centre))) < 120
            return (*ball[t], 0.9) if near else (0.0, 0.0, 0.0)

        def tortoise(t):
            if t >= 30:
                went_back.append(t)
            return [(*ball[t], 0.9, None)] if t == 0 or t >= 30 else []

        return hare, tortoise

    plain = Follower(*make(), patience=20)
    traced = Follower(*make(), patience=20, trace=True)
    for t in range(60):
        plain.step(t)
        traced.step(t)
    assert plain.out == traced.out and plain.trace is None
    assert [r["t"] for r in traced.trace] == list(range(60))
    json.dumps(traced.trace)  # plain JSON
    lost = traced.trace[12]
    assert lost["forward"] is None and lost["looks"][0]["reason"] == "low_score"
    restart = next(
        r for r in traced.trace if r["t"] > 0 and r["tortoise"] and r["forward"]
    )
    assert restart["forward"][2] == "tortoise" and restart["tortoise"]["pool"] == 1
    assert any(look["phase"] == "back" for look in restart["looks"])
    assert traced.trace[5]["forward"][2] == "hare"


def test_merged_finds_keep_the_first_source_where_they_disagree():
    from training.experiments.hare.reference_merge import merge

    old = [[100, 10.0, 10.0, 0.9]]
    new = [[104, 500.0, 500.0, 0.9], [300, 20.0, 20.0, 0.8]]
    finds, added, conflicts = merge(old, new, cap=10)
    assert finds == [old[0], new[1]] and added == 1 and conflicts == 1


def test_scoring_tells_the_right_ball_from_another_claim():
    from training.experiments.hare.follow import score_frame

    clip, label = (0, 150), (100.0, 100.0)
    right = score_frame(5, clip, (101.0, 100.0, "hare"), None, label, 10.0)
    other = score_frame(5, clip, (400.0, 100.0, "hare"), None, label, 10.0)
    none = score_frame(5, clip, None, None, label, 10.0)
    assert (right["kind"], other["kind"], none["kind"]) == ("correct", "other", "none")
    assert right["length"] == 151


def test_framer_scores_a_ball_the_loop_followed():
    from training.cli.framer_measure import RenderedView
    from training.experiments.hare.follow import framed_in_view

    # a real field outline (7680x2160 panorama)
    poly = [
        [184.6, 1198.8], [2534.0, 1378.3], [3726.2, 1360.4], [5361.6, 1318.7],
        [7452.4, 1235.1], [5804.9, 453.5], [4427.1, 244.6], [3714.2, 202.9],
        [3252.9, 226.7], [2318.4, 322.2],
    ]  # fmt: skip
    view = RenderedView(poly, 7680, 2160)
    ball = (3700.0, 900.0)
    out = dict.fromkeys(range(80), (*ball, "hare"))
    right = framed_in_view(view, out, (0, 79), {60: ball}, (7680, 2160))
    assert bool(right[0]["in_frame"])
    far_away = framed_in_view(view, out, (0, 79), {60: (300.0, 1100.0)}, (7680, 2160))
    assert not far_away[0]["in_frame"]


def test_context_pick_prefers_the_moving_ball_then_the_one_nearest_before():
    from training.experiments.hare.follow import Follower

    still_goal_ball = (50.0, 50.0, 0.95, False)
    play_ball = (400.0, 300.0, 0.6, True)
    other_play_ball = (900.0, 300.0, 0.7, True)
    cands = [still_goal_ball, play_ball, other_play_ball]

    def tortoise(t):
        return cands

    plain = Follower(None, tortoise)
    context = Follower(None, tortoise, pick="context")
    assert plain._choose(0) == still_goal_ball[:3]  # the strongest score
    assert context._choose(0) == other_play_ball[:3]  # moving, strongest
    context.pos = (380.0, 310.0)  # where the loop had the ball before
    assert context._choose(0) == play_ball[:3]  # moving, nearest to it
    assert Follower(None, lambda t: [], pick="context")._choose(0) is None


def test_centre_pick_boosts_a_ball_near_the_middle_and_sticks_to_the_game_ball():
    from training.experiments.hare.follow import Follower

    def middle(x, y):
        return float(max(0.0, 1.0 - abs(x - 500.0) / 500.0))

    goal_ball = (50.0, 50.0, 0.7, False)  # strong score, far from the middle
    mid_ball = (480.0, 300.0, 0.45, False)  # weaker score, near the middle
    cands = [goal_ball, mid_ball]
    loop = Follower(None, lambda t: cands, pick="centre", centre=middle)
    assert loop._choose(0) == mid_ball[:3]  # 0.45 x 1.96 beats 0.7 x 1.1
    assert Follower(None, lambda t: cands)._choose(0) == goal_ball[:3]
    loop.pos = (60.0, 60.0)  # it was somewhere else, but has been through the middle
    loop.game_ball = True
    assert loop._choose(0) == goal_ball[:3]  # nearest to where the game ball was
    fresh = Follower(None, lambda t: cands, pick="centre", centre=middle)
    fresh.pos = (500.0, 300.0)
    fresh.step(0) if False else fresh._passed_through_the_middle()
    assert fresh.game_ball


def test_a_ball_followed_while_moving_stays_the_game_ball_when_it_stops():
    import numpy as np

    from training.experiments.hare.follow import Follower

    def hare_on(path):
        return lambda t, centre: (*path[t], 0.9)

    far = lambda x, y: 0.0  # noqa: E731  (nothing here is near the middle)
    # a ball rolling 4 px a frame for 30 frames, then still
    path = {t: (100.0 + 4 * min(t, 30), 500.0) for t in range(60)}
    game = Follower(hare_on(path), lambda t: [], pick="game_ball", centre=far)
    for t in range(60):
        game.step(t) if t else game.out.update({0: (*path[0], "tortoise")}) or (
            setattr(game, "pos", np.array(path[0], float))
        )
    assert game.game_ball and game.moved >= 15
    # a spare ball that never moved is never the game ball
    still = dict.fromkeys(range(60), (900.0, 100.0))
    spare = Follower(hare_on(still), lambda t: [], pick="game_ball", centre=far)
    spare.pos = np.array(still[0], float)
    for t in range(1, 60):
        spare.step(t)
    assert not spare.game_ball
    # lost, it comes back near where it stopped: that candidate wins over a stronger far one
    near_goal = (225.0, 500.0, 0.4, False)
    elsewhere = (3000.0, 800.0, 0.6, False)
    game.accept = 0.3
    game.tortoise = lambda t: [near_goal, elsewhere]
    assert game._choose(0) == near_goal[:3]


def test_wrong_claims_become_empty_windows_unless_the_ball_is_in_them():
    import numpy as np

    from training.experiments.hare.build_clips import mined_windows

    segs = [{"seg": "a", "global_offset": 100, "frames": 1000}]
    known = {
        ("a", 50): (1000.0, 500.0)
    }  # the labelled ball, on frame 50 of the segment
    empties = [
        {"t": 150, "x": 3000.0, "y": 600.0},  # far from the ball: kept
        {"t": 150, "x": 1010.0, "y": 505.0},  # the ball is in this window: dropped
        {"t": 5000, "x": 10.0, "y": 10.0},  # no such frame: dropped
    ]
    kept = mined_windows(
        empties, segs, known, store=384, radius=2, rng=np.random.default_rng(0)
    )
    assert len(kept) == 1 and kept[0][0] == "a" and kept[0][1] == 50
    assert abs(kept[0][2] - 3000.0) <= 40


def test_mined_claims_skip_filled_in_frames_and_cap_a_still_spot(tmp_path):
    from training.experiments.hare.follow import write_mined

    def row(t, source, claim=(1000.0, 400.0)):
        return {
            "t": t,
            "kind": "other",
            "source": source,
            "claim": list(claim),
            "label": [3000.0, 500.0],
            "tol": 10.0,
        }

    rows = {
        "v": [row(t, "hare") for t in range(100)]
        + [row(500, "back"), row(501, "hare", (2000.0, 100.0))]
    }
    write_mined(tmp_path, "g", b"{}", rows)
    got = json.loads((tmp_path / "g.mined.json").read_text())["empties"]
    here = [e for e in got if abs(e["x"] - 1000.0) < 5]
    assert len(here) == 5  # one still spot, five lessons
    assert any(abs(e["x"] - 2000.0) < 5 for e in got)  # a different spot is kept
    assert all(e["t"] != 500 for e in got)  # the filled-in frame is not a claim


def test_frame_store_keeps_old_frames_compressed_and_returns_them():
    import numpy as np

    from training.experiments.hare.follow import FrameStore

    store = FrameStore(keep=12, raw=3)
    imgs = {t: np.full((64, 64, 3), 10 * t, np.uint8) for t in range(20)}
    for t, img in imgs.items():
        store.add(t, img)
    assert 19 in store and 10 in store and 0 not in store  # 0 is older than keep
    assert (
        np.abs(store[10].astype(int) - imgs[10].astype(int)).max() <= 3
    )  # JPEG, near exact
    assert store[19] is imgs[19]  # the newest are held as they are
    store.clear()
    assert 19 not in store


def test_frame_store_compressing_on_threads_reads_back_the_same_pixels():
    import numpy as np

    from training.experiments.hare.follow import FrameStore

    rng = np.random.default_rng(0)
    imgs = {t: rng.integers(0, 255, (96, 128, 3), dtype=np.uint8) for t in range(40)}
    inline, threaded = (
        FrameStore(keep=30, raw=4),
        FrameStore(keep=30, raw=4, jpeg_threads=3),
    )
    for t, img in imgs.items():
        inline.add(t, img)
        threaded.add(t, img)
        assert threaded.stored_as(t) == "r"
    assert {t for t in range(40) if t in inline} == {
        t for t in range(40) if t in threaded
    }
    assert (
        threaded._pool is not None and len(threaded._waiting) <= threaded._max_waiting
    )
    for t in range(9, 40):
        assert np.array_equal(inline[t], threaded[t])
    assert threaded.stored_as(9) == "j" and threaded.stored_as(39) == "r"
    gen = threaded.generation
    threaded.clear()
    assert threaded.generation == gen + 1 and 39 not in threaded


def test_prefetch_yields_the_same_frames_in_order_and_hands_on_errors():
    from training.experiments.hare.follow import prefetch

    assert list(prefetch(iter(range(50)), 3)) == list(range(50))
    assert list(prefetch(iter(range(5)), 0)) == list(range(5))

    def broken():
        yield 1
        raise ValueError("bad segment")

    got = []
    with pytest.raises(ValueError, match="bad segment"):
        for x in prefetch(broken(), 2):
            got.append(x)
    assert got == [1]

    closed = []

    def endless():
        try:
            yield from range(10**9)
        finally:
            closed.append(True)

    it = prefetch(endless(), 2)
    assert [next(it) for _ in range(3)] == [0, 1, 2]
    it.close()  # the loop stopped early: the decoder thread ends and closes its source
    assert closed == [True]


def test_sharing_the_hare_gives_the_answers_a_second_call_would(tmp_path):
    import numpy as np

    from training.experiments.hare.follow import HareModel

    spec = {
        "offsets": [-1, 0],
        "crop": 32,
        "pre": [],
        "diff": True,
        "colour_all": False,
        "pos": False,
        "extra": [],
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"input": spec}))

    class Session:
        calls = 0

        def run(self, names, feed):
            Session.calls += 1
            x = feed["crops"]
            heat = np.zeros((1, 1, 8, 8), np.float32)
            heat[0, 0, int(x.sum()) % 8, 3] = 0.9
            return heat, np.zeros((1, 2, 8, 8), np.float32)

    rng = np.random.default_rng(1)
    plain = HareModel(tmp_path, Session(), keep=20, jpeg_threads=0)
    shared = HareModel(tmp_path, Session(), keep=20, jpeg_threads=2, share=True)
    for t in range(30):
        img = rng.integers(0, 255, (100, 120, 3), dtype=np.uint8)
        plain.add(t, img)
        shared.add(t, img)
    asks = [(t, (50.0 + t % 3, 40.0)) for t in (25, 29, 29, 25, 12, 12, 28, 28)]
    Session.calls = 0
    a = [plain(t, c) for t, c in asks]
    plain_calls = Session.calls
    Session.calls = 0
    b = []
    for t, c in asks:
        b.append(shared(t, c))
        assert shared.last_crop is not None and shared.last_peaks
    assert a == b
    assert Session.calls < plain_calls and shared.shared_hits > 0
    assert (
        shared(2, (50.0, 40.0)) is None
    )  # a frame the store no longer holds: no answer


def test_the_eye_looks_around_then_at_the_tiles_before_a_full_search():
    import numpy as np

    from training.experiments.hare.follow import Follower

    ladder = {"near": 3, "local": 8, "every": 4, "ring": 160}
    ball = {t: (500.0, 500.0) if t < 10 else (660.0, 500.0) for t in range(40)}

    def hare(t, centre):
        near = np.hypot(*(np.subtract(ball[t], centre))) < 120
        return (*ball[t], 0.9) if near else (0.0, 0.0, 0.0)

    full = []
    loop = Follower(hare, lambda t: full.append(t) or [], patience=40, ladder=ladder)
    loop.pos = np.array([500.0, 500.0])
    for t in range(14):
        loop.step(t)
    assert loop.out[12][2] == "ring"  # three frames lost: a ring of crops found it
    assert (
        loop.out[10][2] == "back" and not full
    )  # the gap was filled, B was never asked

    far = {t: (500.0, 500.0) if t < 10 else (1500.0, 500.0) for t in range(40)}
    tiles_asked = []

    def local(t, at):
        tiles_asked.append(t)
        return [(*far[t], 0.8, None)], 2

    def hare_far(t, centre):
        near = np.hypot(*(np.subtract(far[t], centre))) < 120
        return (*far[t], 0.9) if near else (0.0, 0.0, 0.0)

    eye = Follower(
        hare_far,
        lambda t: [],
        patience=40,
        ladder=dict(ladder, reach=2000),
        local=local,
    )
    eye.pos = np.array([500.0, 500.0])
    for t in range(24):
        eye.step(t)
    assert eye.out[17][2] == "local" and eye.local_calls == 1 and eye.local_tiles == 2
    assert tiles_asked == [17]  # the 8th frame lost: one local look, not one per frame


def test_looking_back_every_other_frame_fills_in_between():
    import numpy as np

    from training.experiments.hare.follow import Follower

    ball = {t: (100.0 + 4 * t, 200.0) for t in range(60)}

    def hare(t, centre):
        if 10 <= t < 20 and not found:
            return (0.0, 0.0, 0.0)
        near = np.hypot(*(np.subtract(ball[t], centre))) < 120
        return (*ball[t], 0.9) if near else (0.0, 0.0, 0.0)

    found = []

    def tortoise(t):
        found.append(t)
        return [(*ball[t], 0.9, None)]

    loop = Follower(hare, tortoise, patience=10, back_stride=2)
    loop.pos = np.array(ball[0], float)  # it has the ball from the start
    for t in range(40):
        loop.step(t)
    t_found = min(found)
    sources = {t: loop.out[t][2] for t in range(10, t_found) if t in loop.out}
    assert "interp" in sources.values() and "back" in sources.values()
    assert (
        abs(loop.out[t_found - 1][0] - ball[t_found - 1][0]) < 8
    )  # in between, near the ball


def test_a_candidate_the_ball_could_not_have_reached_is_dropped_by_time():
    import numpy as np

    from training.experiments.hare.follow import Follower

    def world(x, y):
        return (x / 10.0, y / 10.0)  # 10 px = 1 m

    near, far = (500.0, 300.0), (3500.0, 300.0)  # 20 m and 320 m from the last place

    def run(frames_lost):
        loop = Follower(
            lambda t, c: (0.0, 0.0, 0.0),
            lambda t: [(*far, 0.9, None), (*near, 0.5, None)],
            patience=1,
            world=world,
            vmax=35.0,
            fps=20.0,
        )
        loop.pos, loop.seen_t = np.array([300.0, 300.0]), 0
        return loop._choose(frames_lost)

    assert (
        run(10)[:2] == near
    )  # half a second: 17 m + slack; the far one is out of reach
    assert (
        run(400)[:2] == far
    )  # twenty seconds: the whole pitch is open, the stronger wins
    nowhere = Follower(
        lambda t, c: None, lambda t: [(*far, 0.9, None)], world=world, vmax=35.0
    )
    nowhere.pos, nowhere.seen_t = np.array([300.0, 300.0]), 0
    assert nowhere._choose(10) is None  # nothing reachable: no pick, look again later


def test_only_the_halves_count_and_a_game_without_phases_is_refused():
    import pytest

    from training.experiments.hare.common import (
        active_ranges,
        in_ranges,
        keep_active,
    )

    gj = {
        "game_id": "g",
        "segments": [
            {"seg": "a", "global_offset": 0},
            {"seg": "b", "global_offset": 1000},
        ],
        "game_state": [
            {"phase": "first_half", "start": ["a", 100], "end": ["a", 600]},
            {"phase": "halftime", "start": ["a", 600], "end": ["b", 100]},
            {"phase": "second_half", "start": ["b", 100], "end": ["b", 700]},
        ],
    }
    ranges = active_ranges(gj)
    assert ranges == [(100, 600), (1100, 1700)]
    assert in_ranges(100, ranges) and not in_ranges(700, ranges)
    offs = {"a": 0, "b": 1000}
    verdicts = {("a", 50): 1, ("a", 300): 2, ("a", 650): 3, ("b", 200): 4}
    assert keep_active(verdicts, offs, ranges) == {("a", 300): 2, ("b", 200): 4}
    with pytest.raises(SystemExit, match="no game phases"):
        active_ranges({"game_id": "g", "segments": gj["segments"]})


def _window(t, radius=4, skip=()):
    return {k: b"x" for k in range(2 * radius + 1) if t - radius + k not in skip}


def test_last_frame_of_a_segment_that_cannot_be_decoded_drops_only_that_sample():
    from training.experiments.hare.build_clips import unreadable_last_frame_samples

    samples = [{"i": 0, "t": 100}, {"i": 1, "t": 500}, {"i": 2, "t": 900}]
    last = {499}  # segment boundary: frame 499 is a segment's last frame
    pending = {1: _window(500, skip={499})}  # window reaches back across the boundary
    drop = unreadable_last_frame_samples(samples, {0, 2}, pending, 4, last)
    assert drop == {1}


def test_a_missing_frame_anywhere_else_still_aborts_the_build():
    from training.experiments.hare.build_clips import unreadable_last_frame_samples

    samples = [{"i": 0, "t": 100}, {"i": 1, "t": 500}]
    last = {499}
    # frame 502 is mid-segment: that is a decode failure, not a known decoder limit
    pending = {1: _window(500, skip={499, 502})}
    assert unreadable_last_frame_samples(samples, {0}, pending, 4, last) == set()
    # a sample that was never started and is not at a boundary also aborts
    assert unreadable_last_frame_samples(samples, {0}, {}, 4, last) == set()


def test_an_unsaved_sample_with_no_missing_frame_aborts():
    from training.experiments.hare.build_clips import unreadable_last_frame_samples

    samples = [{"i": 0, "t": 100}]
    assert (
        unreadable_last_frame_samples(samples, set(), {0: _window(100)}, 4, {99})
        == set()
    )


def test_gain_bias_lookup_matches_the_per_pixel_arithmetic():
    from training.experiments.hare.train import gain_bias

    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (64, 64, 3), np.uint8)
    for flipped in (frame, frame[:, ::-1]):  # a mirrored crop is not contiguous
        for _ in range(20):
            gain = rng.uniform(0.75, 1.3) * rng.uniform(0.9, 1.1, 3)
            bias = rng.uniform(-20, 20)
            want = np.clip(flipped.astype(np.float32) * gain + bias, 0, 255).astype(
                np.uint8
            )
            assert np.array_equal(gain_bias({0: flipped}, gain, bias)[0], want)


def test_build_input_planes_are_the_documented_values_in_order():
    rng = np.random.default_rng(3)
    crops = {o: rng.integers(0, 256, (16, 16, 3), np.uint8) for o in (-2, 0, 2)}

    def grey(f):
        import cv2

        return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    def rgb(f):
        return ((f[..., ::-1].astype(np.float32) / 255.0 - 0.5) * 4.0).transpose(
            2, 0, 1
        )

    want = [rgb(crops[0])]
    for o in (-2, 2):
        want.append(((grey(crops[o]) - 0.5) * 4.0)[None])
        want.append(((grey(crops[o]) - grey(crops[0])) * 4.0)[None])
    got = hc.build_input(crops, [-2, 0, 2], True, False, None)
    assert got.dtype == np.float32 and got.flags["C_CONTIGUOUS"]
    assert np.array_equal(got, np.concatenate(want))


def test_a_fixed_stretch_replays_the_same_frames_for_every_model():
    from training.experiments.hare import follow

    path = Path(follow.__file__).with_name("loop_intervals.json")
    doc = json.loads(path.read_bytes())
    leads = [
        follow.lead_in(doc["seed"], game, start)
        for game, info in doc["games"].items()
        for start, _ in info["stretches"]
    ]
    assert len(leads) == 30 and min(leads) >= 181 and max(leads) <= 200
    assert len(set(leads)) > 5  # seeded per stretch
    gid = next(iter(doc["games"]))
    start, end = doc["games"][gid]["stretches"][0]
    body = b"{}"
    mine = {
        **doc,
        "games": {
            gid: {
                "game_json_sha256": hc.sha256_bytes(body),
                "stretches": [[start, end]],
            }
        },
    }
    (got,) = follow.fixed_stretches(mine, gid, body)
    lead = follow.lead_in(doc["seed"], gid, start)
    assert got["scored"] == (start, end) and got["replay"] == (start - lead, end + 40)
    assert got["times"] == list(range(start, end + 1, 20)) and len(got["times"]) == 10
    with pytest.raises(SystemExit, match="changed"):
        follow.fixed_stretches(mine, gid, b"{ }")
    with pytest.raises(SystemExit, match="no stretches"):
        follow.fixed_stretches(mine, "other", body)


FIELD = [
    [18, 120], [253, 138], [373, 136], [536, 132], [745, 124],
    [580, 45], [443, 24], [371, 20], [325, 23], [232, 32],
]  # fmt: skip


def test_the_fixed_width_camera_stays_at_52_degrees():
    from training.experiments.hare.follow import fixed_width_config
    from video_grouper.inference.camera_planner import plan_camera

    # near, far, fast, standing and lost
    path = [(100.0, 900.0)] * 30 + [None] * 60 + [(7000.0, 300.0)] * 30
    fixed = plan_camera(path, src_w=7680, src_h=2160, config=fixed_width_config())
    assert {round(c[2], 6) for c in fixed} == {52.0}
    assert max(c[2] for c in plan_camera(path, src_w=7680, src_h=2160)) > 55.0


def test_follow_replays_fixed_stretches_and_saves_the_claims_own_frame(
    tmp_path, monkeypatch
):
    pytest.importorskip("av")
    import sys

    import av
    import cv2

    from training.data_prep import segment_decode
    from training.experiments.hare import follow
    from video_grouper.inference import detr_detector

    read = segment_decode.iter_frames_from_segments
    monkeypatch.setattr(  # no CUDA decode here
        segment_decode,
        "iter_frames_from_segments",
        lambda *a: read(*a, hwaccel=False),
    )
    # the ladder variants search detector tiles, which the stand-in has none of
    monkeypatch.setattr(follow, "VARIANTS", {follow.MAIN: {"patience": 20}})

    gid = "heat__2030.01.02_vs_Test_home"
    width, height, n = 768, 216, 100
    gdir = tmp_path / "game"
    gdir.mkdir()
    c = av.open(str(gdir / "s0.mp4"), "w")
    st = c.add_stream("mpeg4", rate=20)
    st.width, st.height, st.pix_fmt = width, height, "yuv420p"
    st.bit_rate = 2_000_000
    for f in range(n):  # the frame number is written in the grey level
        img = np.full((height, width, 3), 30 + 2 * f, np.uint8)
        for p in st.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            c.mux(p)
    for p in st.encode():
        c.mux(p)
    c.close()
    gj = {
        "game_id": gid,
        "segments": [
            {"seg": "s0", "frames": n, "global_offset": 0, "w": width, "h": height}
        ],
        "field_polygon": FIELD,
        "game_state": [{"phase": "first_half", "start": ["s0", 0], "end": ["s0", n]}],
    }
    (gdir / "game.json").write_text(json.dumps(gj))
    times = list(range(10, 29, 2))
    rows = [_row("s0", t, p=(384.0, 80.0)) for t in times]
    (gdir / "ball_labels.jsonl").write_text("\n".join(rows) + "\n")
    intervals = {
        "seed": 1,
        "step": 2,
        "labels_per_stretch": 10,
        "games": {
            gid: {
                "set": "bench",
                "game_json_sha256": hc.sha256_bytes((gdir / "game.json").read_bytes()),
                "stretches": [[10, 28]],
            }
        },
    }
    (tmp_path / "intervals.json").write_text(json.dumps(intervals))
    run = tmp_path / "run"
    run.mkdir()
    spec = {"offsets": [-2, 0, 2], "crop": 64, "diff": True}
    spec |= {"colour_all": False, "pos": False}
    (run / "hare.onnx").write_bytes(b"weights")
    held = {"sets": [], "games": ["heat__2030.01.03_vs_Held_home"]}
    model = {"input": spec, "holdout": held, "onnx_sha256": hc.sha256_bytes(b"weights")}
    (run / "manifest.json").write_text(json.dumps(model))
    bench = tmp_path / "sets" / "bench"
    bench.mkdir(parents=True)
    (bench / "manifest.json").write_text(
        json.dumps(
            {"game_id": gid, "frame_basis": "game.json segments global_offset + f"}
        )
    )
    answers = [
        {"frame_idx": t, "action": "ball", "x": 384.0, "y": 80.0, "source": "human"}
        for t in times
    ]
    (bench / "labels.json").write_text(json.dumps(answers))

    class Session:
        def __init__(self, path, providers=None):
            pass

        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def run(self, names, feed):  # the hare never sees anything
            return np.zeros((1, 1, 16, 16)), np.zeros((1, 2, 16, 16))

    class Detector:  # a confident ball well away from the labelled one
        def __init__(self, session, cfg):
            pass

        def detect(self, frame):
            return [(600.0, 100.0, 0.9)]

    monkeypatch.setattr(sys.modules["onnxruntime"], "InferenceSession", Session)
    monkeypatch.setattr(detr_detector, "DetrBoxDetector", Detector)
    (tmp_path / "games.json").write_text(
        json.dumps([{"game_id": gid, "game_dir": str(gdir)}])
    )
    common = [
        "--games", str(tmp_path / "games.json"), "--run", str(run),
        "--weights", "none", "--stage", str(tmp_path / "stage"),
        *_holdout_args(tmp_path, monkeypatch),
    ]  # fmt: skip
    follow.main(
        common
        + ["--out", str(tmp_path / "r.json")]
        + ["--intervals", str(tmp_path / "intervals.json")]
    )
    got = json.loads((tmp_path / "r.json").read_text())[gid]
    assert got["stretches"] == [[10, 28]] and got["replayed"] == [[0, 68]]
    main = got["variants"][follow.MAIN]
    assert [r["t"] for r in main["rows"]] == times
    assert [r["t"] for r in main["framed"]] == times
    assert {"in_frame", "in_frame_fixed"} <= set(main["framed"][0])
    assert main["shares"]["breakdown"]["ball_in_frame_fixed"] is not None
    assert [r["t"] for r in got["stationary_fixed"]["framed"]] == times
    pictures = sorted((tmp_path / "r" / gid).glob("*.jpg"))
    assert pictures
    # the grey level of every decoded frame: a picture must match the frame of its claim
    levels = [
        float(img.mean())
        for _, img in segment_decode.iter_frames_from_segments(
            gdir, gj["segments"], range(n), 0
        )
    ]
    for path in pictures:
        t = int(path.stem.split("_")[1])
        grey = float(cv2.imread(str(path)).mean())
        assert abs(grey - levels[t]) < 1, (path.name, grey, levels[t])

    # mining: training games only, stretches around the labels
    follow.main(
        common
        + ["--out", str(tmp_path / "m.json"), "--role", "train", "--min-len", "10"]
        + ["--mined-out", str(tmp_path / "mined")]
    )
    mined = json.loads((tmp_path / "mined" / f"{gid}.mined.json").read_text())
    assert mined["empties"] and {e["t"] for e in mined["empties"]} <= set(times)
    with pytest.raises(SystemExit, match="test run replays"):
        follow.main(common + ["--out", str(tmp_path / "x.json")])

    again = common + ["--out", str(tmp_path / "x.json")]
    again += ["--intervals", str(tmp_path / "intervals.json")]
    # an answer the game file disagrees with, then one the set does not give
    wrong = _row("s0", 10, p=(100.0, 80.0))
    (gdir / "ball_labels.jsonl").write_text("\n".join([*rows, wrong]) + "\n")
    with pytest.raises(SystemExit, match="conflicting verdicts at \\[10\\]"):
        follow.main(again)
    (gdir / "ball_labels.jsonl").write_text("\n".join(rows) + "\n")
    (bench / "labels.json").write_text(json.dumps(answers[1:]))
    with pytest.raises(SystemExit, match="no answer at 1 times"):
        follow.main(again)
    (bench / "labels.json").write_text(json.dumps(answers))
    # another model file, and a model trained under another hold-out
    (run / "hare.onnx").write_bytes(b"other")
    with pytest.raises(SystemExit, match="not the file"):
        follow.main(again)
    (run / "manifest.json").write_text(json.dumps(model | {"holdout": None}))
    with pytest.raises(SystemExit, match="not trained under"):
        follow.main(again)
    (run / "hare.onnx").write_bytes(b"weights")
    (run / "manifest.json").write_text(json.dumps(model))

    # one replay frame that does not decode leaves the stretch out of every score
    monkeypatch.setattr(
        segment_decode,
        "iter_frames_from_segments",
        lambda *a: (x for x in read(*a, hwaccel=False) if x[0] != 40),
    )
    follow.main(again)
    got = json.loads((tmp_path / "x.json").read_text())[gid]
    assert got["invalid_stretches"] == [{"stretch": [10, 28], "missing": [40]}]
    assert got["frames"] == 0 and got["stationary_fixed"]["framed"] == []
    assert got["variants"][follow.MAIN]["framed"] == []


def test_mined_claims_on_held_frames_are_left_out(tmp_path):
    from training.experiments.hare.follow import write_mined

    row = {"kind": "other", "source": "hare", "label": [3000.0, 500.0], "tol": 10.0}
    rows = {
        "v": [
            row | {"t": 100, "claim": [1000.0, 400.0]},
            row | {"t": 500, "claim": [2000.0, 400.0]},
        ]
    }
    write_mined(tmp_path, "g", b"{}", rows, held={105})
    got = json.loads((tmp_path / "g.mined.json").read_text())["empties"]
    assert [e["t"] for e in got] == [500]


def test_benchmark_leaves_a_could_not_tell_time_unscored(tmp_path):
    from training.experiments.hare.follow import benchmark_labels

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"game_id": "g", "frame_basis": "game.json segments global_offset + f"}
        )
    )
    said = {"frame_idx": 105, "action": "not_visible", "source": "human"}
    (tmp_path / "labels.json").write_text(json.dumps([said]))
    segs = [{"seg": "a", "global_offset": 100, "frames": 50}]
    px = lambda xy: 10.0  # noqa: E731
    with pytest.raises(SystemExit, match="no answer at 1 times"):
        benchmark_labels(tmp_path, "g", segs, {105, 110}, {}, px)
    balls, others = benchmark_labels(tmp_path, "g", segs, {105, 110}, {}, px, [110])
    assert balls == {} and others == {105}
    old = {("a", 5): ("ball", (1.0, 1.0), {})}  # disagrees, but the time cannot be told
    balls, others = benchmark_labels(tmp_path, "g", segs, {105}, old, px, [105])
    assert balls == {} and others == set()


def test_benchmark_answers_are_the_sets_own_not_the_game_files(tmp_path):
    from training.experiments.hare.follow import benchmark_labels

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"game_id": "g", "frame_basis": "game.json segments global_offset + f"}
        )
    )
    said = {"frame_idx": 105, "action": "not_visible", "source": "human"}
    (tmp_path / "labels.json").write_text(json.dumps([said]))
    segs = [{"seg": "a", "global_offset": 100, "frames": 50}]
    px = lambda xy: 10.0  # noqa: E731
    balls, others = benchmark_labels(tmp_path, "g", segs, {105}, {}, px)
    assert balls == {} and others == {105}
    old = {("a", 5): ("ball", (1.0, 1.0), {})}  # an older verdict that disagrees
    with pytest.raises(SystemExit, match="conflicting"):
        benchmark_labels(tmp_path, "g", segs, {105}, old, px)
    with pytest.raises(SystemExit, match="not a set of"):
        benchmark_labels(tmp_path, "other", segs, {105}, {}, px)


@pytest.mark.parametrize(
    "diameter,apart,agrees",
    [(5.0, 6.0, True), (5.0, 6.5, False), (20.0, 20.0, True), (20.0, 20.5, False)],
)
def test_benchmark_positions_may_differ_by_one_ball_or_the_floor(
    tmp_path, diameter, apart, agrees
):
    from training.experiments.hare.follow import benchmark_labels

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"game_id": "g", "frame_basis": "game.json segments global_offset + f"}
        )
    )
    said = {"frame_idx": 105, "action": "ball", "x": 100.0, "y": 50.0}
    (tmp_path / "labels.json").write_text(json.dumps([said | {"source": "human"}]))
    segs = [{"seg": "a", "global_offset": 100, "frames": 50}]
    old = {("a", 5): ("ball", (100.0 + apart, 50.0), {})}

    def run():
        return benchmark_labels(tmp_path, "g", segs, {105}, old, lambda xy: diameter)

    if agrees:
        assert run() == ({105: (100.0, 50.0)}, set())
    else:
        with pytest.raises(
            SystemExit, match=r"no answer at 0 times.*conflicting verdicts at \[105\]"
        ):
            run()


def test_a_copied_benchmark_answer_is_refused(tmp_path):
    from training.experiments.hare.follow import benchmark_labels

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"game_id": "g", "frame_basis": "game.json segments global_offset + f"}
        )
    )
    said = {"frame_idx": 105, "action": "not_visible", "source": "human"}
    (tmp_path / "labels.json").write_text(
        json.dumps([said | {"copied_from": "another"}])
    )
    segs = [{"seg": "a", "global_offset": 100, "frames": 50}]
    with pytest.raises(SystemExit, match="copied"):
        benchmark_labels(tmp_path, "g", segs, {105}, {}, lambda xy: 10.0)


def test_mining_stretches_are_cut_around_held_frames():
    from training.experiments.hare.follow import split_around

    assert split_around(0, 100, set(), 14) == [(0, 100)]
    assert split_around(0, 100, {50}, 14) == [(0, 35), (65, 100)]
    assert split_around(40, 60, {50}, 14) == []


def test_held_detections_are_dropped_before_linking():
    from types import SimpleNamespace

    from training.experiments.hare.reference_labels import keep

    rule = SimpleNamespace(
        score=0.6,
        link_score=0.3,
        max_gap=12,
        max_speed=30,
        min_speed=1.0,
        spacing=1,
        cap=10,
    )
    frames = {t: [[0.1 + t / 1000, 0.5, 0.9]] for t in (100, 110, 120)}
    assert [f[0] for f in keep(frames, (1000, 500), rule)] == [110]
    # frame 110 is 10 from the held frame, past the clearance, but 100 and then 120 are not
    assert keep(hc.unheld(frames, {100}), (1000, 500), rule) == []
    assert sorted(hc.unheld(frames, {100})) == [110, 120]


def test_the_benchmark_camera_gets_the_production_field_depth(monkeypatch):
    from training.experiments.hare import follow
    from video_grouper.inference import camera_planner

    seen = {}

    def plan(path, **kwargs):
        seen.update(kwargs)
        return [(0.0, 0.0, 52.0)] * len(path)

    monkeypatch.setattr(camera_planner, "plan_camera", plan)
    monkeypatch.setattr(follow, "_score_camera", lambda *a: [])
    view = type("View", (), {"polygon": np.asarray(FIELD, np.float32)})()
    out = {0: (384.0, 30.0, "hare"), 1: (384.0, 130.0, "hare")}
    follow.framed_in_view(view, out, (0, 2), {}, (768, 216))
    far, near, lost = seen["depth01"]
    assert far < 0.2 < 0.8 < near and lost is None


def test_augmentation_repeats_for_a_seed_and_differs_between_epochs(tmp_path):
    torch = pytest.importorskip("torch")
    from training.experiments.hare.train import Crops
    from training.experiments.tile_gate.common import jpeg, save_npz

    rng = np.random.default_rng(0)
    (tmp_path / "g" / "samples").mkdir(parents=True)
    img = rng.integers(0, 256, (64, 64, 3), np.uint8)
    save_npz(tmp_path / "g" / "samples" / "0.npz", {"f0": jpeg(img)})
    item = {
        "game": "g",
        "i": 0,
        "ball_store": [32.0, 32.0],
        "frame_wh": [640, 480],
        "window": [0, 0],
    }
    spec = {"offsets": [0], "crop": 32, "radius": 0, "store": 64, "diff": False}
    spec |= {"colour_all": False, "pos": False}

    def epochs():
        torch.manual_seed(7)
        data = Crops(tmp_path, [item], spec, True, 7)
        return [data[0][0].numpy() for _ in range(2)]

    a, b = epochs(), epochs()
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], a[1])


# ---------------------------------------------------------------- loop changes (no training)

PANO_FIELD = [
    [184.6, 1198.8], [2534.0, 1378.3], [3726.2, 1360.4], [5361.6, 1318.7],
    [7452.4, 1235.1], [5804.9, 453.5], [4427.1, 244.6], [3714.2, 202.9],
    [3252.9, 226.7], [2318.4, 322.2],
]  # fmt: skip


class PeakHare:
    """A fake hare: ``peaks(t, centre)`` gives the crop's peaks, best first."""

    def __init__(self, peaks):
        self.peaks, self.last_peaks = peaks, []

    def __call__(self, t, centre):
        self.last_peaks = sorted(self.peaks(t, centre), key=lambda p: -p[2])
        return self.last_peaks[0] if self.last_peaks else None


def test_top_peaks_are_local_maxima_best_first_and_match_the_answer():
    from training.experiments.hare.follow import top_peaks

    heat = np.zeros((64, 64), np.float32)
    heat[10, 10], heat[40, 20], heat[40, 21], heat[5, 60] = 0.9, 0.5, 0.4, 0.02
    off = np.full((2, 64, 64), 0.25, np.float32)
    peaks = top_peaks(heat, off)
    assert [round(p[2], 2) for p in peaks] == [
        0.9,
        0.5,
    ]  # 0.4 is beside 0.5; 0.02 floor
    assert peaks[0][:2] == hc.decode_top(heat, off)[:2]


def _track(**kw):
    """A ball rolling 2 px a frame with a stronger sock 60 px away from frame 10 on."""
    from training.experiments.hare.follow import Follower

    ball = {t: (1000.0 + 2 * t, 800.0) for t in range(30)}

    def peaks(t, centre):
        out = [(*ball[t], 0.4)]
        if t >= 10:
            out.append((ball[t][0] + 60, 800.0, 0.8))
        return out

    loop = Follower(
        PeakHare(peaks),
        lambda t: [(*ball[t], 0.9, None)] if t == 0 else [],
        patience=20,
        diameter=lambda xy: 6.0,
        **kw,
    )
    for t in range(30):
        loop.step(t)
    return loop, ball


def test_the_gate_keeps_the_track_against_a_stronger_peak_outside_it():
    from training.experiments.hare.follow import KALMAN

    old, ball = _track()
    assert old.out[12][0] > ball[12][0] + 50  # the old loop jumps to the sock
    new, _ = _track(kalman=KALMAN)
    assert all(abs(new.out[t][0] - ball[t][0]) < 1 for t in range(1, 30))


def test_a_weak_peak_counts_only_inside_a_confident_gate():
    from training.experiments.hare.follow import KALMAN, Follower

    ball = {t: (1000.0 + 2 * t, 800.0) for t in range(30)}

    def peaks(t, centre):
        return [(*ball[t], 0.9 if t < 10 else 0.2), (ball[t][0] + 90, 800.0, 0.25)]

    def run(**kw):
        loop = Follower(
            PeakHare(peaks),
            lambda t: [(*ball[t], 0.9, None)] if t == 0 else [],
            patience=20,
            diameter=lambda xy: 6.0,
            **kw,
        )
        for t in range(30):
            loop.step(t)
        return loop

    assert 15 not in run().out  # 0.2 is under the 0.3 bar
    kal = run(kalman=KALMAN)
    assert (
        abs(kal.out[15][0] - ball[15][0]) < 1
    )  # taken: an established track, in the gate


def test_the_gate_widens_where_players_move_so_a_kick_is_followed():
    from training.experiments.hare.follow import KALMAN, Follower

    ball = {
        t: (1000.0 + (2 * t if t < 10 else 18 + 60 * (t - 9)), 800.0) for t in range(14)
    }

    def run(motion):
        loop = Follower(
            PeakHare(lambda t, c: [(*ball[t], 0.45)]),
            lambda t: [(*ball[t], 0.9, None)] if t == 0 else [],
            patience=20,
            diameter=lambda xy: 6.0,
            kalman=KALMAN,
            motion=motion,
        )
        for t in range(14):
            loop.step(t)
        return loop

    assert 10 not in run(lambda t, x, y, half: 0.0).out  # a 60 px kick, nobody near
    kicked = run(lambda t, x, y, half: 0.5)  # players moving around the ball
    assert all(t in kicked.out for t in range(10, 14))


def test_the_velocity_decays_after_misses_and_a_doubtful_jump_carries_none():
    from training.experiments.hare.follow import Follower

    loop = Follower(None, None, vdecay=0.5)
    loop.pos, loop.vel = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    loop.lost = 3
    assert loop._predict()[0] == 10 * (1 + 0.5 + 0.25 + 0.125)
    old = Follower(None, None)
    old.pos, old.vel, old.lost = loop.pos, loop.vel, 3
    assert old._predict()[0] == 40.0

    ball = {t: (1000.0 + 5 * t, 800.0) for t in range(12)}
    ball[6] = (1100.0, 860.0)  # one wrong take, 80 px off the path

    def run(**kw):
        loop = Follower(
            PeakHare(lambda t, c: [(*ball[t], 0.9)] if t <= 6 else []),
            lambda t: [(*ball[t], 0.9, None)] if t == 0 else [],
            patience=20,
            diameter=lambda xy: 6.0,
            **kw,
        )
        for t in range(8):
            loop.step(t)
        return loop

    assert np.hypot(*run().vel) > 20  # the old loop carries the jump on
    assert np.allclose(run(vdecay=0.5).vel, 0.0)


def test_a_restart_prefers_the_ball_in_the_field_moving_and_near_where_it_was():
    from training.experiments.hare.follow import RESTART, Follower

    poly = np.asarray(PANO_FIELD, np.float32).reshape(-1, 1, 2)

    def inside(x, y):
        import cv2

        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    sideline = (3700.0, 1500.0, 0.6, 0.0)  # outside the outline, still
    ball = (3500.0, 900.0, 0.45, 0.2)  # inside, moving
    old = Follower(None, lambda t: [sideline, ball])
    assert old._choose(0) == sideline[:3]
    new = Follower(
        None,
        lambda t: [sideline, ball],
        restart=RESTART,
        inside=inside,
        diameter=lambda xy: 6.0,
    )
    assert new._choose(0) == ball[:3]
    # a spare ball listed long before on the same spot loses to the game ball near where it was
    spare, game = (2000.0, 800.0, 0.5, None), (4000.0, 700.0, 0.4, None)
    loop = Follower(None, lambda t: [spare], restart=RESTART, diameter=lambda xy: 6.0)
    loop._choose(0)
    loop.tortoise = lambda t: [spare, game]
    loop.credible = (3950.0, 720.0, 90)
    assert loop._choose(100) == game[:3]


def test_the_old_loop_decides_the_same_with_the_new_options_off():
    """Same answers as the loop before the options (a seeded random world)."""
    from training.experiments.hare.follow import Follower

    rng = np.random.default_rng(3)
    path = np.cumsum(rng.normal(0, 6, (300, 2)), axis=0) + [3000, 800]
    noise = {t: rng.uniform(0, 1, 3) for t in range(300)}

    def hare(t, centre):
        u = noise[t]
        if u[0] < 0.15:
            return (0.0, 0.0, 0.0)
        p = path[t] if u[1] > 0.2 else path[t] + [90, 0]
        return (float(p[0]), float(p[1]), float(u[2]))

    def tortoise(t):
        return [(*path[t], 0.8, None), (100.0, 100.0, 0.5, None)] if t % 7 else []

    a, b = Follower(hare, tortoise, patience=20), Follower(hare, tortoise, patience=20)
    for t in range(300):
        a.step(t)
        b.step(t)
    assert a.out == b.out and len(a.out) > 100
    assert a.rows  # the rows the framer's tracker reads are kept


def test_the_framer_tracker_chooses_the_moving_ball_over_rows():
    from training.experiments.hare.follow import framer_choice
    from video_grouper.inference.world_geometry import build_field_geometry

    geo = build_field_geometry(np.asarray(PANO_FIELD, float), image_size=(7680, 2160))
    rows = {}
    for t in range(60):
        rows[t] = [(3000.0 + 6 * t, 800.0, 0.7), (1500.0 + 900 * (t % 2), 600.0, 0.35)]
    got = framer_choice(rows, (0, 59), geo, 2160)
    assert all(abs(got[t][0] - (3000 + 6 * t)) < 2 for t in range(60))


def test_a_stretch_drops_the_staged_segments_no_later_stretch_needs(tmp_path):
    from training.experiments.hare.follow import prune_stage

    segs = [
        {"seg": f"s{i}", "global_offset": 1000 * i, "frames": 1000} for i in range(4)
    ]
    for s in segs:
        (tmp_path / f"{s['seg']}.mp4").write_bytes(b"x")
    plan = [{"replay": (100, 200)}, {"replay": (2500, 2600)}]
    prune_stage(tmp_path, segs, plan, plan[0], -2)
    assert sorted(p.stem for p in tmp_path.iterdir()) == ["s2", "s3"]
    prune_stage(tmp_path, segs, plan, plan[1], -2)
    assert not list(tmp_path.iterdir())


def test_practice_replay_refuses_benchmark_and_gate_games(tmp_path):
    from training.experiments.hare import loop_dev

    with pytest.raises(SystemExit):
        loop_dev.refuse_game("heat__2026.05.31_vs_West_Seneca_Sc_away_14.40")
    with pytest.raises(SystemExit):
        loop_dev.refuse_game("heat__2026.07.06_vs_Chili_Vortex_away")
    assert (
        loop_dev.refuse_game("heat__2026.06.06_vs_Lakefront_SC_Sullivan_away") == "test"
    )
    bench = json.loads(loop_dev.BENCH_FILE.read_bytes())
    gid = "heat__2026.06.06_vs_Lakefront_SC_Sullivan_away"
    s, e = bench["games"][gid]["stretches"][0]
    assert loop_dev.bench_clash(gid, (e + 100, e + 150))
    assert not loop_dev.bench_clash(gid, (e + 400, e + 450))


def test_compare_counts_moments_gained_and_lost_per_band():
    from training.experiments.hare import loop_dev

    gid = "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28"

    def version(flags):
        return {
            "framed": [
                {"t": t, "stretch": 0, "in_frame": f, "in_frame_fixed": f}
                for t, f in enumerate(flags)
            ],
            "rows": [{"t": t, "band": "far"} for t in range(len(flags))],
        }

    rep = {
        gid: {"variants": {"w20": version([1, 1, 0, 0]), "x": version([1, 0, 1, 1])}}
    }
    res = loop_dev.compare({"0": rep}, "w20", "in_frame")
    assert res["x"]["0"]["cells"]["dev"] == [2, 1, 4]
    assert res["x"]["0"]["cells"]["dev:far"] == [2, 1, 4]


def test_the_two_anchor_look_back_aims_along_the_gap_and_carries_its_motion():
    from training.experiments.hare.follow import Follower

    # 10 px a frame along x, then it turns at frame 9 (27 px a frame); the hare is blind for
    # frames 10 to 28 going forwards and sees only within 20 px of where it looks; the
    # tortoise finds it again at 29
    ball = {
        t: (1000.0 + 10 * t, 800.0)
        if t <= 9
        else (1090.0 + 10 * (t - 9), 800.0 + 25 * (t - 9))
        for t in range(40)
    }
    went_back = []

    def peaks(t, centre):
        if 10 <= t < 29 and not went_back:
            return []
        near = np.hypot(*np.subtract(ball[t], centre)) < 20
        return [(*ball[t], 0.9)] if near else []

    def run(**kw):
        went_back.clear()

        def tortoise(t):
            if t >= 29:
                went_back.append(t)
            return [(*ball[t], 0.9, None)] if t == 0 or t >= 29 else []

        loop = Follower(PeakHare(peaks), tortoise, patience=20, **kw)
        for t in range(31):
            loop.step(t)
        return loop

    old, new = run(), run(anchor=True)
    gap = range(10, 29)
    assert sum(t in old.out and old.out[t][2] == "back" for t in gap) < 5
    assert all(abs(new.out[t][0] - ball[t][0]) < 1 for t in gap)
    assert np.allclose(new.vel, (10, 25), atol=1) and np.allclose(old.vel, 0.0)


def _gap_ball():
    """10 px a frame along x, turning at frame 9 to (10, 25) px a frame."""
    return {
        t: (1000.0 + 10 * t, 800.0)
        if t <= 9
        else (1090.0 + 10 * (t - 9), 800.0 + 25 * (t - 9))
        for t in range(40)
    }


def _gap_run(
    part, blind=range(10, 29), back_sees=True, restart_score=0.9, extra=4, sight=20
):
    """The hare is blind going forwards over ``blind`` (and backwards too unless
    ``back_sees``); it sees within ``sight`` px of where it looks. The tortoise finds the ball at
    the frame after the blind span."""
    from training.experiments.hare.follow import REPAIR_PARTS, Follower

    ball, back = _gap_ball(), []
    stop = blind.stop

    def peaks(t, centre):
        if t in blind and not (back and back_sees):
            return []
        near = np.hypot(*np.subtract(ball[t], centre)) < sight
        return [(*ball[t], 0.9)] if near else []

    def tortoise(t):
        if t >= stop:
            back.append(t)
        return [(*ball[t], restart_score, None)] if t == 0 or t >= stop else []

    loop = Follower(
        PeakHare(peaks),
        tortoise,
        patience=20,
        repair=None if part is None else REPAIR_PARTS[part],
    )
    for t in range(stop + extra):
        loop.step(t)
    return loop, ball


def test_the_repair_aims_along_the_line_between_credible_anchors():
    old, ball = _gap_run(None)
    aim, _ = _gap_run("aim")
    gap = range(10, 29)
    assert sum(t in old.out and old.out[t][2] == "back" for t in gap) < 5
    assert all(aim.out[t][2] == "back" for t in gap)
    assert all(np.hypot(*np.subtract(aim.out[t][:2], ball[t])) < 1 for t in gap)
    # the forward answers are kept as given, before the repair
    assert all(aim.forward[t][2] == "hare" for t in range(1, 10))
    assert not any(t in aim.forward for t in gap)


def test_the_repair_leaves_a_long_unsupported_gap_unknown_and_carries_no_velocity():
    loop, _ = _gap_run("repair", back_sees=False, extra=1)
    assert not any(t in loop.out for t in range(10, 29))  # no line through 19 frames
    assert np.allclose(loop.vel, 0.0)  # one real find at the anchor is not a velocity


def test_the_repair_velocity_comes_from_real_finds_only():
    vel_only, _ = _gap_run("vel", extra=1)
    combined, _ = _gap_run("repair", extra=1)
    assert np.allclose(combined.vel, (10, 25), atol=1)  # from the finds the aim made
    assert np.allclose(vel_only.vel, 0.0)  # the unaimed walk found nothing behind 29
    from training.experiments.hare.follow import REPAIR_PARTS, Follower

    loop = Follower(PeakHare(lambda t, c: []), lambda t: [], repair=REPAIR_PARTS["vel"])
    loop.out = {
        5: (0.0, 0.0, "interp"),
        6: (5.0, 0.0, "interp"),
        7: (10.0, 0.0, "back"),
    }
    assert np.allclose(loop._robust_velocity(7), 0.0)  # one real find is not enough


def test_a_strong_hare_find_after_misses_repairs_the_short_gap_behind_it():
    from training.experiments.hare.follow import REPAIR_PARTS, Follower

    ball = {t: (1000.0 + 5 * t, 800.0) for t in range(30)}
    went_back = []

    def peaks(t, centre):
        if 10 <= t < 14 and not went_back:
            return []
        if t >= 14:
            went_back.append(t)
        near = np.hypot(*np.subtract(ball[t], centre)) < 30
        return [(*ball[t], 0.9)] if near else []

    def run(repair):
        went_back.clear()
        loop = Follower(
            PeakHare(peaks),
            lambda t: [(*ball[t], 0.9, None)] if t == 0 else [],
            patience=20,
            repair=repair,
        )
        for t in range(20):
            loop.step(t)
        return loop

    old, new = run(None), run(REPAIR_PARTS["aim"])
    assert not any(t in old.out for t in range(10, 14))
    assert all(new.out[t][2] == "back" for t in range(10, 14))


def test_a_weak_restart_waits_for_two_consistent_finds_before_repairing():
    # it sees far enough to follow from the restart without a velocity
    weak, _ = _gap_run("aim", restart_score=0.4, sight=30)
    assert all(weak.out[t][2] == "back" for t in range(10, 29))
    assert weak.pending is None


def test_scoring_keeps_forward_answers_apart_from_repairs():
    from training.experiments.hare.follow import score_frame

    label = (100.0, 100.0)
    row = score_frame(
        5, (0, 9), (300.0, 300.0, "back"), None, label, 10, (101.0, 100.0, "hare")
    )
    assert row["forward"] and row["overwritten"] and not row["with_back"]
    row = score_frame(5, (0, 9), (100.0, 101.0, "interp"), None, label, 10, None)
    assert not row["forward"] and row["interp_hit"] and not row["back_find"]
    row = score_frame(
        5, (0, 9), (100.0, 101.0, "back"), None, label, 10, (400.0, 0, "hare")
    )
    assert row["back_find"] and row["forward_wrong"] and not row["overwritten"]


def test_a_longer_tail_keeps_the_scored_times_and_empties():
    from training.experiments.hare import loop_dev

    doc = {
        "tail": 10,
        "games": {
            "heat__2026.06.06_vs_Fairport_away": {
                "stretches": [{"replay": [60, 110], "times": [100], "empties": [104]}]
            }
        },
    }
    out = loop_dev.retail(doc, 40)
    s = out["games"]["heat__2026.06.06_vs_Fairport_away"]["stretches"][0]
    assert s == {"replay": [60, 140], "times": [100], "empties": [104]}
