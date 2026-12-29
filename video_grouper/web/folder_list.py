"""Choosing a folder in a web page: a field, and a list of this computer's drives and
folders. The browser can't give a page the path of a folder on its own computer, so
the service lists what its account can see.
"""

import html
import os
import shutil
import stat
import string
import sys
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from video_grouper.utils import video_folder

PATH = "/api/folders"

JS = """
<script>
document.querySelectorAll("[data-choose]").forEach((button) => {
  const field = document.getElementById(button.dataset.choose);
  const list = document.querySelector('[data-list="' + button.dataset.choose + '"]');
  async function show(at) {
    try {
      const answer = await fetch("__PATH__?at=" + encodeURIComponent(at));
      if (!answer.ok) throw answer.status;
      list.innerHTML = await answer.text();
      list.hidden = false;
    } catch (e) { list.hidden = true; }
  }
  button.addEventListener("click", () => list.hidden ? show("") : (list.hidden = true));
  list.addEventListener("click", (event) => {
    const hit = event.target.closest("button");
    if (!hit) return;
    if ("open" in hit.dataset) { show(hit.dataset.open); return; }
    if ("use" in hit.dataset) field.value = hit.dataset.use;
    list.hidden = true;
    field.focus();
  });
});
</script>
""".replace("__PATH__", PATH)


def field(name: str, label: str, path: str, problem: str = "") -> str:
    """The folder's path and the button that opens the list. *problem*: why the
    folder can't be used, shown next to it."""
    said = invalid = ""
    if problem:
        said = f'<p class="err" id="{name}-problem">{html.escape(problem)}</p>'
        invalid = f' aria-invalid="true" aria-describedby="{name}-problem" autofocus'
    return (
        '<div class="folder">'
        f'<input id="{name}" name="{name}" type="text" value="{html.escape(path)}" '
        f'aria-label="{label}" spellcheck="false"{invalid}>'
        f'<button type="button" class="btn btn-secondary" data-choose="{name}">'
        f"Choose&hellip;</button></div>{said}"
        f'<div class="panel folder-list" data-list="{name}" hidden></div>'
    )


def build_router() -> APIRouter:
    router = APIRouter()

    @router.get(PATH, response_class=HTMLResponse)
    def folders(at: str = "") -> HTMLResponse:
        """What is in the folder *at*; without one, Videos and the drives."""
        if at and not video_folder.is_network(Path(at)) and os.path.isdir(at):
            return HTMLResponse(_inside(Path(at)))
        return HTMLResponse(_top())

    return router


def _button(path: str, name: str, note: str = "") -> str:
    return (
        f'<button type="button" class="path-chip" data-open="{html.escape(path)}">'
        f"<span>{html.escape(name)}</span><small>{html.escape(note)}</small></button>"
    )


def _panel(title: str, buttons: str, rows: str) -> str:
    return (
        f'<div class="row"><strong>{html.escape(title)}</strong>{buttons}'
        '<button type="button" class="btn btn-ghost btn-sm">Cancel</button></div>'
        f'<div class="path-list">{rows}</div>'
    )


def _top() -> str:
    rows = ""
    videos = video_folder.recorded(video_folder.USER_VIDEOS)
    if videos and os.path.isdir(videos):
        rows += _button(videos, "Videos", videos)
    if sys.platform == "darwin":
        return _panel("Choose a drive or folder", "", _mac_places())
    if os.name == "nt":
        drives = [f"{letter}:\\" for letter in string.ascii_uppercase]
        drives = [d for d in drives if os.path.exists(d)]
    else:
        drives = ["/"]
    rows += "".join(
        _button(d, f"Drive {d[:2]}" if d != "/" else d, free_space(d)) for d in drives
    )
    return _panel("Choose a drive or folder", "", rows)


def _mac_places() -> str:
    movies = Path.home() / "Movies"
    rows = _button(str(movies), "Movies", free_space(str(movies)))
    for drive in sorted(Path("/Volumes").iterdir()):
        # Not the link to the Mac's own disk, nor disk images and recovery disks.
        if drive.is_mount() and not drive.is_symlink() and os.access(drive, os.W_OK):
            rows += _button(str(drive), drive.name, free_space(str(drive)))
    return rows + _button("/", "This Mac", free_space("/"))


def free_space(path: str) -> str:
    """ "812 GB free" on the drive the folder is, or will be, on; "" if unknown."""
    for there in (Path(path), *Path(path).parents):
        try:
            return f"{shutil.disk_usage(there).free // 10**9} GB free"
        except OSError:
            continue
    return ""


def _is_windows_own(entry: os.DirEntry) -> bool:
    """Hidden and system folders, and those of Windows and its programs."""
    try:
        attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    except OSError:
        return True
    if attributes & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM):
        return True
    own = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)")
    return os.path.normcase(entry.path) in {
        os.path.normcase(os.environ[name]) for name in own if name in os.environ
    }


def _inside(folder: Path) -> str:
    try:
        names = sorted(
            (
                e.name
                for e in os.scandir(folder)
                if e.name[0] not in ".$" and e.is_dir() and not _is_windows_own(e)
            ),
            key=str.lower,
        )
    except OSError:
        names = []
    above = "" if folder.parent == folder else str(folder.parent)
    if str(folder) == video_folder.recorded(video_folder.USER_VIDEOS):
        above = ""  # the list started there
    buttons = (
        f'<button type="button" class="btn btn-ghost btn-sm" '
        f'data-open="{html.escape(above)}">Back</button>'
        f'<button type="button" class="btn btn-secondary btn-sm" '
        f'data-use="{html.escape(str(folder))}">Use this folder</button>'
    )
    return _panel(
        str(folder), buttons, "".join(_button(str(folder / n), n) for n in names)
    )
