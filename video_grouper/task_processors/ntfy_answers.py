"""Which recording a phone answer is about, and which questions are settled."""

import os
import re

from video_grouper.models.match_info import details_entered

#: What the status page answers too. The others are asked about finished games.
_DETAILS = {"was_there_a_match", "team_info", "game_start_time", "game_end_time"}

_ABOUT = re.compile(r"\s*\[recording ([^\]]+)\]\s*$", re.IGNORECASE)


def is_answered(group_dir: str, task_type: str) -> bool:
    return task_type in _DETAILS and details_entered(group_dir)


def tag_answer(body: str, group_dir: str) -> str:
    """Name the recording in a button's answer: a tap on an old notification
    must not answer the question about another game."""
    return f"{body} [recording {os.path.basename(os.path.normpath(group_dir))}]"


def split_answer(response: str) -> tuple[str, str]:
    """The answer, and the recording it names ("" for a typed answer)."""
    found = _ABOUT.search(response)
    return (response[: found.start()], found[1]) if found else (response, "")
