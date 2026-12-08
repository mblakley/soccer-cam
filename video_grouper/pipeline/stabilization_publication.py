"""Keep a stabilization request bound to its own rendered video and upload."""

from hashlib import file_digest
from pathlib import Path

from video_grouper.utils.atomic_json import read_json, update_json

KEY = "stabilization_publication"


def render_identity(path: Path) -> dict[str, str]:
    """Identify the completed output before it becomes eligible for upload."""
    with path.open("rb") as media:
        return {
            "output_path": str(path.resolve()),
            "output_sha256": file_digest(media, "sha256").hexdigest(),
        }


def prepare_publication(
    state: dict, request_id: str, rendered: dict[str, str], *, upload: bool
) -> None:
    """Use a fresh tracked upload while retaining the previously published ID."""
    identity = {"request_id": request_id, **rendered}
    previous = state.get(KEY) or {}
    if all(previous.get(key) == value for key, value in identity.items()):
        return
    uploaded = dict(state.get("uploaded_videos") or {})
    tracked_id = uploaded.get("processed")
    if previous and previous.get("status") in {"rendered", "submitted", "blocked"}:
        tracked_id = previous.get("previous_video_id")
    if not upload:
        state[KEY] = {**identity, "previous_video_id": tracked_id, "status": "local"}
        return
    state[KEY] = {**identity, "previous_video_id": tracked_id, "status": "rendered"}
    uploaded.pop("processed", None)
    state["uploaded_videos"] = uploaded
    state["youtube_availability"] = None


def read_publication(group_dir: Path) -> dict | None:
    state = read_json(str(group_dir / "state.json"))
    publication = state.get(KEY) if isinstance(state, dict) else None
    return (
        publication
        if isinstance(publication, dict) and publication.get("request_id")
        else None
    )


def record_outcome(
    group_dir: Path,
    publication: dict,
    *,
    status: str,
    video_id: str | None = None,
    error: str | None = None,
) -> bool:
    """Apply the upload result only if the same request and render still own it."""
    accepted = False

    def mutate(state: dict) -> None:
        nonlocal accepted
        current = state.get(KEY) or {}
        if any(
            current.get(k) != publication[k] for k in ("request_id", "output_sha256")
        ):
            return
        if current.get("status") in {"published", "blocked"}:
            return
        if video_id and video_id == current.get("previous_video_id"):
            return
        uploaded = state.get("uploaded_videos") or {}
        if (
            status in {"submitted", "published"}
            and uploaded.get("processed") != video_id
        ):
            return
        current.update(status=status, video_id=video_id, error=error)
        if status == "published":
            state["status"] = "complete"
        if status == "blocked":
            state["status"] = "upload_blocked"
            if current.get("previous_video_id"):
                state["uploaded_videos"] = {
                    **uploaded,
                    "processed": current["previous_video_id"],
                }
        accepted = True

    update_json(str(group_dir / "state.json"), mutate, strict=True)
    return accepted
