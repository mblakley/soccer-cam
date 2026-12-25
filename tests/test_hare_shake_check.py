"""The check of the shake measurement: a movement put in by hand has the right sign and size, and a bad method fails."""

import cv2
import numpy as np

from tests.test_hare import PANO_FIELD
from tests.test_hare_shake_cost import clip
from training.experiments.hare import shake_check as sc
from training.experiments.hare.shake_cost import tracked


def test_a_patch_is_moved_by_what_is_asked():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (400, 600), np.uint8)
    luma, region = cv2.GaussianBlur(noise, (0, 0), 2), (60, 60, 240, 400)
    here = sc.cut_at(luma, region, 0, 0)
    for way in ((3, 0), (0, -2), (0.5, 0), (0, 1.5)):
        shift, share = tracked(here, sc.cut_at(luma, region, *way))
        assert np.allclose(shift, way, atol=0.05) and share > 0.5
    assert sc.cut_at(luma, region, 61, 0) is None


def test_the_rule_tells_a_sound_method_from_one_that_reports_too_little(monkeypatch):
    shifts = np.random.default_rng(4).uniform(-3, 3, (42, 2))
    field = np.asarray(PANO_FIELD, np.float32) / 4
    monkeypatch.setattr(sc, "DISTANCES", (0.5, 1, 4))
    monkeypatch.setattr(sc, "reported", lambda a, b: np.asarray(tracked(a, b)[0]))
    good = sc.measure(clip(shifts), field, 20)
    assert sc.wrong(good) == []
    assert good["tree line"]["real"]["pairs_that_move"] >= 30
    monkeypatch.setattr(sc, "reported", lambda a, b: np.asarray(tracked(a, b)[0]) / 2)
    bad = sc.wrong(sc.measure(clip(shifts), field, 20))
    assert any(v.startswith("same 4 px") for v in bad)
    assert any(v.startswith("real: slope 0.50") for v in bad)
