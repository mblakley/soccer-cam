"""What a camera is called on the pages."""

import pytest

from video_grouper.web import camera_names, overview


@pytest.mark.parametrize(
    ("name", "shown"),
    [("default", "Camera"), ("camera2", "Camera 2"), ("Field cam", "Field cam")],
)
def test_a_name_setup_gave_is_shown_in_words(name, shown):
    assert camera_names.shown(name) == shown
    assert camera_names.named(shown, name) == name  # the saved one stays
    assert camera_names.named(" North goal ", name) == "North goal"


def test_status_names_a_camera_only_when_there_are_more():
    away = {"name": "default", "connected": False}
    assert "while the camera is unplugged" in overview.camera([away]).more
    two = overview.camera([away, {"name": "camera2", "connected": True}])
    assert "while Camera is unplugged" in two.more
