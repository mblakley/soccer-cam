"""Clips from a tag file: which recording, where the tags are, and the clips."""

import asyncio
import json
import re
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.test_tag_file import tag, tag_file
from video_grouper.models import MatchInfo
from video_grouper.task_processors.register_tasks import register_service_tasks
from video_grouper.task_processors.tag_clip_processor import (
    ARCHIVED,
    NOT_READY,
    TagClipProcessor,
)
from video_grouper.task_processors.tasks.clips.tag_clip_task import TagClipTask
from video_grouper.utils import ffmpeg_utils
from video_grouper.utils.config import TTTConfig, create_default_config
from video_grouper.utils.paths import get_trimmed_video_path
from video_grouper.utils.tag_file import read_tag_file
from video_grouper.web import tag_clips as tag_pages
from video_grouper.web.auth_server import create_app

GAME = "2026.07.01-10.00.00"  # 14:00 UTC; its video starts 10 seconds in
FPS = 10


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """Real videos here, not conftest's."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """Real files here, not conftest's."""


@pytest.fixture
def clips(tmp_path) -> TagClipProcessor:
    config = create_default_config(tmp_path / "config.ini", str(tmp_path))
    config.app.timezone = "America/New_York"
    config.storage.min_free_gb = 0
    return TagClipProcessor(str(tmp_path), config)


def level(second: float) -> int:
    """How bright the picture is at that second of the game's video."""
    return 40 + 3 * int(second + 1e-6)


def film(path: Path, seconds: int, key: int = 1) -> None:
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=FPS)
        video.width, video.height, video.pix_fmt = 256, 72, "yuv420p"
        video.options = {"g": str(FPS * key), "sc_threshold": "0", "crf": "5"}
        for i in range(seconds * FPS):
            gray = np.full((108, 256), 128, np.uint8)
            gray[:72] = level(i / FPS)
            frame = av.VideoFrame.from_ndarray(gray, format="yuv420p")
            out.mux(video.encode(frame))
        out.mux(video.encode(None))


def record(
    storage: Path, name: str = GAME, *, status="complete", minutes=1, video=True
) -> Path:
    """A recording as the pipeline leaves it. Returns its full-field video."""
    group = storage / name
    group.mkdir()
    start = name[:10].replace(".", "-") + "T" + name[11:].replace(".", ":")
    end = start[:14] + f"{int(start[14:16]) + minutes:02}" + start[16:]
    camera = {"file_path": str(group / "a.mp4"), "start_time": start, "end_time": end}
    state = {"status": status, "files": {"a": camera}}
    (group / "state.json").write_text(json.dumps(state), "utf-8")
    ini = group / "match_info.ini"
    ini.write_text(
        "[MATCH]\nmy_team_name = Reds\nopponent_team_name = Rovers\nlocation = home\n"
        "start_time_offset = 00:00:10\n",
        "utf-8",
    )
    raw = Path(
        get_trimmed_video_path(
            str(group), MatchInfo.from_file(str(ini)), str(storage), create_dir=False
        )
    )
    raw.parent.mkdir(exist_ok=True)
    if video:
        film(raw, 50)
    return raw


def tags_at(*times: str) -> list[dict]:
    return [
        tag(id=str(i), tagged_at=f"2026-07-01T{t}Z", label="Tag", highlight=False)
        for i, t in enumerate(times)
    ]


def found(clips, *times) -> list[tuple[str, int, str]]:
    tags = read_tag_file(tag_file(*tags_at(*times))).tags
    return [(r.name, r.tags, r.problem) for r in clips.recordings(tags)]


# -- which recording ---------------------------------------------------------


def test_of_two_games_that_day_the_one_with_most_tags_comes_first(clips, tmp_path):
    record(tmp_path, video=True)
    record(tmp_path, "2026.07.01-12.00.00")
    record(tmp_path, "2026.07.02-10.00.00")
    assert found(clips, "16:00:10", "16:04:00", "14:00:20") == [
        ("2026.07.01-12.00.00", 2, ""),
        (GAME, 1, ""),
    ]
    assert found(clips, "18:00:00") == []


def test_the_camera_time_is_read_with_the_right_time_zone_that_day(clips, tmp_path):
    record(tmp_path, "2026.11.01-10.00.00")  # the clocks went back that night
    tags = read_tag_file(tag_file(tag(tagged_at="2026-11-01T15:00:20Z"))).tags
    assert [r.tags for r in clips.recordings(tags)] == [1]


def test_a_game_that_cant_be_cut_says_why(clips, tmp_path):
    record(tmp_path, status="combined", video=False)
    assert found(clips, "14:00:20") == [(GAME, 1, NOT_READY)]
    state = tmp_path / GAME / "state.json"
    state.write_text(state.read_text().replace("combined", "archived"))
    assert found(clips, "14:00:20") == [(GAME, 1, ARCHIVED)]


def test_a_game_on_its_way_to_the_archive_is_left_alone(clips, tmp_path):
    record(tmp_path)
    clips.config.archive.after_upload = "move"
    assert found(clips, "14:00:20") == [(GAME, 1, ARCHIVED)]


@pytest.mark.asyncio
async def test_a_game_whose_ball_video_is_still_being_made_uses_the_full_field(
    clips, tmp_path
):
    raw = record(tmp_path, status="trimmed")
    video = await clips.video(GAME)
    assert video is not None and video.path == str(raw) and video.full_field


# -- pictures and clips ------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [1, 10])
async def test_pictures_are_a_second_apart_whatever_the_recording(tmp_path, key):
    film(tmp_path / "a.mp4", 30, key)
    pictures = await ffmpeg_utils.stills(str(tmp_path / "a.mp4"), 5.0, 12.0, 128)
    assert [at for at, _ in pictures] == pytest.approx(
        [5, 6, 7, 8, 9, 10, 11, 12], abs=0.11
    )
    assert all(jpeg.startswith(b"\xff\xd8") for _, jpeg in pictures)


@pytest.mark.asyncio
async def test_a_clip_can_be_made_smaller_and_existing_ones_stay_as_they_were(tmp_path):
    film(tmp_path / "a.mp4", 5)
    for name, limits in (("whole", {}), ("small", {"max_width": 128, "max_mbit": 1})):
        out = tmp_path / f"{name}.mp4"
        await ffmpeg_utils.extract_clip(
            str(tmp_path / "a.mp4"), 1, 3, str(out), **limits
        )
        with av.open(str(out)) as clip:
            video = clip.streams.video[0]
            size = (video.width, video.height)
            assert size == ((256, 72) if name == "whole" else (128, 36))
            frames = [f.to_ndarray()[: size[1]].mean() for f in clip.decode(video)]
        assert len(frames) == 2 * FPS
        assert frames[0] == pytest.approx(level(1), abs=3)


def first_picture(path: Path) -> tuple[float, float]:
    """Its brightness, and how long the clip is."""
    with av.open(str(path)) as clip:
        length = float(clip.duration / 1e6)
        return float(next(clip.decode(video=0)).to_ndarray()[:72].mean()), length


@pytest.fixture
def web(clips, tmp_path):
    app = create_app(TTTConfig(enabled=False), str(tmp_path), tag_clips=clips)
    headers = {"origin": "http://localhost:8765"}
    with TestClient(app, base_url="http://localhost:8765", headers=headers) as client:
        yield client


def open_file(web, content: bytes):
    return web.post("/tags", files={"file": ("any name.bin", content)})


def go_to_clips(web, content: bytes, moved: float = 0.0) -> tuple[str, str]:
    """Open a file, take the first recording, and say the first tag happened *moved*
    seconds after where it seemed. Returns the file's address and the clips page."""
    path = open_file(web, content).url.path
    web.post(f"{path}/recording", data={"name": GAME})
    shown = web.get(f"{path}/pictures/0/0").json()
    at = shown["at"][shown["start"]] + moved
    return path, web.post(f"{path}/when", data={"tag": 0, "at": at}).text


def finish(clips: TagClipProcessor) -> None:
    """Make every waiting clip, by a service that starts again."""

    async def run() -> None:
        fresh = TagClipProcessor(clips.storage_path, clips.config)
        await fresh.start()
        while fresh.waiting():
            await asyncio.sleep(0.05)
        await fresh.stop()

    asyncio.run(run())
    clips._queued_items.clear()
    clips._items_by_key.clear()


def test_from_the_file_to_the_clips_without_an_account(web, clips, tmp_path):
    register_service_tasks()
    raw = record(tmp_path)
    before = raw.read_bytes()
    # At 20, 30 and 45 seconds in the game's video, all tagged 4 seconds late.
    listed = tags_at("14:00:30", "14:00:40", "14:00:55", "14:03:00")
    listed[1] |= {"label": "Goal", "player_name": "<b>Sam</b>"}
    content = tag_file(*listed)

    opened = open_file(web, content)
    assert "4 tags for <strong>vs Rovers</strong>" in opened.text
    path = opened.url.path
    asked = web.post(f"{path}/recording", data={"name": GAME})
    # The goal first, as plain text.
    assert "<h2>Goal, &lt;b&gt;Sam&lt;/b&gt;</h2>" in asked.text
    assert "Check another tag" in asked.text
    shown = web.get(f"{path}/pictures/0/0").json()
    assert shown["at"][shown["start"]] == pytest.approx(30, abs=0.2)
    assert web.get(f"{path}/pictures/0/0/3").content.startswith(b"\xff\xd8")

    chosen = web.post(f"{path}/when", data={"tag": 0, "at": 26})
    assert "1 tag is outside" in chosen.text
    codes = re.findall(r'name="tag" value="(\w+)"', chosen.text)
    assert len(codes) == 3
    making = web.post(f"{path}/clips", data={"tag": codes[:2]})
    assert "2 clips to go" in making.text

    finish(clips)
    folder = tmp_path / GAME / "clips"
    made = sorted(folder.iterdir())
    assert [m.name[:-15] for m in made] == ["000-16 Tag Sam", "000-26 Goal b Sam b"]
    for clip, start in zip(made, (1, 11), strict=True):
        assert first_picture(clip) == pytest.approx((level(start), 30), abs=3)
    assert raw.read_bytes() == before
    assert "Your clips are ready" in web.get("/tags").text

    # The same file again: the two are there, only the third can be made.
    path, page = go_to_clips(web, content)
    assert page.count('name="tag"') == 1
    assert "These clips are already there. To make them again, delete them" in page
    web.post(f"{path}/clips", data={"tag": codes})
    assert clips.waiting() == 1
    # And once more while that one waits.
    assert 'name="tag"' not in go_to_clips(web, content)[1]


def test_what_cant_go_on_says_so(web, clips, tmp_path, monkeypatch):
    assert "isn&#x27;t a tag file" in open_file(web, b"hello").text
    assert "No recording here" in open_file(web, tag_file(tag())).text
    gone = web.get("/tags/forgotten/clips")
    assert gone.status_code == 409 and "Open the file again" in gone.text

    record(tmp_path)
    path, page = go_to_clips(web, tag_file(tag()))
    assert "Choose at least one tag." in web.post(f"{path}/clips").text
    code = re.findall(r'name="tag" value="(\w+)"', page)
    monkeypatch.setattr(tag_pages, "check_disk_space", lambda *_: (False, 0.1))
    full = web.post(f"{path}/clips", data={"tag": code})
    assert "enough free space" in full.text and clips.waiting() == 0


def test_a_recording_not_in_the_list_cant_be_chosen(web, clips, tmp_path):
    record(tmp_path)
    path = open_file(web, tag_file(tag())).url.path
    for name in ("..", "2026.07.02-10.00.00", str(tmp_path / GAME)):
        answer = web.post(f"{path}/recording", data={"name": name})
        assert answer.url.path == path
    assert web.get(f"{path}/when").status_code == 409


@pytest.mark.asyncio
async def test_a_clip_of_a_video_that_changed_since_is_not_made(clips, tmp_path):
    raw = record(tmp_path)
    video = await clips.video(GAME)
    await clips.make(GAME, video, read_tag_file(tag_file(tag())).tags, 0)
    [(_, _, task)] = clips._items_by_key.values()
    assert isinstance(task, TagClipTask)
    clips.config.archive.after_upload = "move"
    with pytest.raises(RuntimeError, match="your archive"):
        await clips.process_item(task)
    clips.config.archive.after_upload = "keep"
    raw.write_bytes(b"trimmed again")
    with pytest.raises(RuntimeError, match="changed"):
        await clips.process_item(task)
    await clips.on_item_permanently_failed(task)
    assert not (tmp_path / GAME / "clips").exists()
    assert "1 clip couldn&rsquo;t be made" in tag_pages.render_open(
        "", 0, clips.failed, clips.folder
    )


def test_the_status_page_leads_there_only_when_the_service_can_do_it(
    web, clips, tmp_path
):
    assert 'href="/tags"' in web.get("/").text
    without = create_app(TTTConfig(enabled=False), str(tmp_path))
    with TestClient(without, base_url="http://localhost:8765") as client:
        assert 'href="/tags"' not in client.get("/").text
        assert client.get("/tags").status_code == 404


def test_the_answer_to_a_rejected_file_does_not_reload():
    reloads = 'http-equiv="refresh"'
    assert reloads in tag_pages.render_open("", 2, 0, "clips")
    assert reloads not in tag_pages.render_open("Not a tag file.", 2, 0, "clips")
