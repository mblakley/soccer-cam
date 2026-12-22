from training.data_prep import wind_rating as wr


def audio(levels):
    return {
        "status": "ok",
        "phases": "human",
        "audio": {"sr": 16000},
        "windows": [{"feats": [[0.5, lv, lv + 3.0] for lv in levels]}],
        "k_per_seg": 25,
        "win_s": 6,
        "segments_read": 3,
        "segments_total": 3,
    }


def test_classes_follow_family_thresholds():
    assert wr.classify(-55.0, "reolink") == "calm"
    assert wr.classify(-45.0, "reolink") == "breezy"
    assert wr.classify(-31.0, "reolink") == "windy"
    assert wr.classify(-31.0, "unknown_cam") == "unvalidated"


def test_record_keeps_estimate_and_measurement_apart():
    shake = {"frac_step_over_3px": 0.3, "step2_p50_px": 1.7}
    rec = wr.rating_record(
        audio([-32.0, -30.0, -31.0]), "reolink", "abc123", "2026-12-21", shake
    )
    assert rec["class"] == "windy" and rec["class_source"] == "estimated_from_audio"
    assert rec["measured_shake"]["measured_class"] == "windy"
    assert rec["sampling"]["active_play_only"] and rec["sampling"]["seconds"] == 3
    assert rec["code_sha"] == "abc123" and rec["version"] == wr.VERSION


def test_game_without_audio_is_recorded_as_such():
    rec = wr.rating_record(
        {"status": "no_audio", "windows": []}, "dahua", "abc", "2026-12-21"
    )
    assert rec["class"] == "no_audio" and rec["score"] is None
