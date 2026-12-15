import datetime as dt

import pytest

from video_grouper.inference.field_size import (
    FORMATS,
    field_size,
    format_for_u_age,
    seasonal_year,
    u_age,
)


def test_seasonal_year_turns_over_on_august_first():
    assert seasonal_year(dt.date(2026, 7, 31)) == 2026
    assert seasonal_year(dt.date(2026, 8, 1)) == 2027


def test_u_age_gives_the_format():
    assert u_age(2012, dt.date(2026, 5, 30)) == 14
    assert format_for_u_age(13) == "11v11"
    assert format_for_u_age(12) == "9v9"
    assert format_for_u_age(9) == "7v7"
    with pytest.raises(ValueError):
        format_for_u_age(8)


def test_prior_by_age_group_is_labelled_as_a_prior():
    s = field_size(None, 2012, dt.date(2026, 5, 30))
    assert (s.length_m, s.width_m) == FORMATS["11v11"].nominal
    assert s.source == "prior:11v11 (U14)" and not s.measured
    younger = field_size({}, 2012, dt.date(2024, 6, 20))
    assert younger.source.startswith("prior:9v9") and younger.width_m < 50
    assert s.ball_diameter_m == 0.22 and younger.ball_diameter_m == 0.205
    small = field_size(
        {"field_size_m": {"length": 40.0, "width": 25.0}}, 2018, dt.date(2026, 5, 1)
    )  # U8: no format prior, but a recorded size still wins
    assert (small.length_m, small.ball_diameter_m) == (40.0, 0.205)


def test_a_recorded_size_wins_over_the_prior():
    rec = {"field_size_m": {"length": 104.0, "width": 66.0, "source": "map"}}
    s = field_size(rec, 2012, dt.date(2026, 5, 30))
    assert (s.length_m, s.width_m, s.source, s.measured) == (104.0, 66.0, "map", True)
    with pytest.raises(ValueError):
        field_size({"field_size_m": {"length": 0, "width": 60}}, 2012, None)


def test_no_size_and_no_age_refuses():
    with pytest.raises(ValueError):
        field_size(None, None, dt.date(2026, 5, 30))


def test_training_helper_reads_team_and_date_from_the_game_id():
    pytest.importorskip("cv2")
    from training.world_model.geometry import game_field_size

    assert (
        game_field_size("heat__2026.05.30_vs_Fairport_away").source
        == "prior:11v11 (U14)"
    )
    assert (
        game_field_size("flash__2024.05.01_vs_RNYFC_away").source == "prior:9v9 (U11)"
    )
    with pytest.raises(ValueError):
        game_field_size("unknown")


def test_the_framer_uses_a_recorded_size_and_refuses_an_unnamed_game(monkeypatch):
    pytest.importorskip("scipy")
    from training.cli import clip_framer as cf
    from video_grouper.inference import experiment_framer

    rec = {"field_size_m": {"length": 104.0, "width": 66.0, "source": "map"}}
    seen = {}

    def fake_geometry(polygon, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    obs = {"width": 7680, "height": 2160, "game": "", "field": [[0.1, 0.5]] * 10}
    with pytest.raises(ValueError):  # no game id, no recorded size: no silent default
        cf.plan_clip(obs, None, 0, 10)
    monkeypatch.setattr(experiment_framer, "build_field_geometry", fake_geometry)
    with pytest.raises(RuntimeError, match="stop"):
        cf.plan_clip(
            dict(obs, game="heat__2026.05.30_vs_Fairport_away"),
            None,
            0,
            10,
            field_size=cf.game_field_size("heat__2026.05.30_vs_Fairport_away", rec),
        )
    assert (seen["field_length_m"], seen["field_width_m"]) == (104.0, 66.0)
