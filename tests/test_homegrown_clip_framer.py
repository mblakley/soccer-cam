import json

import numpy as np

from video_grouper.inference import experiment_framer
from video_grouper.pipeline.steps.clip_framer import (
    ClipFramerSettings,
    solve_clip_framer,
)
from video_grouper.pipeline.steps.render import RenderStepConfig, config_for_camera_path


def test_frozen_clip_uses_original_grid_sources_and_projection(tmp_path, monkeypatch):
    art = {
        "src_w": 7680,
        "src_h": 2160,
        "fps": 19.805,
        "n_frames": 21,
        "observation_profile": "legacy_reference",
        "candidate_sources": ["B", "Near"],
        "raw_candidate_frames": {
            str(i): [[1822, 438, 0.329, 8, 0], [1823, 439, 0.49, None, 1]]
            for i in range(0, 21, 4)
        },
        "people": {str(i): [[90, 110, 110, 220]] for i in range(0, 21, 4)},
    }
    settings = ClipFramerSettings(
        select_framer_global_offset=71140,
        select_framer_fps=20,
        select_framer_observation_start=4,
        select_framer_observation_end=17,
        select_framer_start=7,
        select_framer_end=15,
    )
    field = tmp_path / "field_polygon.json"
    field.write_text(json.dumps({"polygon": [[100, 150]] * 10}), encoding="utf-8")

    def plan(obs, near, start, end, **kwargs):
        assert (start, end) == (71147, 71155)
        assert obs["frames"].tolist() == [71144, 71148, 71152, 71156]
        assert obs["times"].tolist() == [g / 20 for g in obs["frames"]]
        assert (
            obs["balls"][0][0][:3]
            == np.asarray([1822 / 7680, 438 / 2160, 0.329], dtype=np.float32).tolist()
        )
        assert near["71148"] == [[1823, 439, 0.49]]
        assert kwargs["reference_projection"]
        assert not kwargs["recover_camera_track"]
        assert kwargs["near_canvas"] is None
        track = {"frames": [71148, 71152], "ball_xy": [[1822, 438], [1780, 451]]}
        return [[2769.2174, 754.0812, 56.458]] * (end - start), {"fps": 20}, track

    monkeypatch.setattr(experiment_framer, "plan_clip", plan)
    trajectory = tmp_path / "trajectory.json"
    proposal = solve_clip_framer(art, str(field), trajectory, settings)
    path = json.loads(proposal.read_bytes())
    assert len(path["frames"]) == 21
    assert path["frames"][7] == [2769.22, 754.08, 56.46]
    assert json.loads(trajectory.read_bytes())[8] == [1822, 438]
    assert config_for_camera_path(RenderStepConfig(), path).render_experiment_projection
