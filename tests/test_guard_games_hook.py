"""The hook that keeps a session from opening a game kept for testing (``.claude/hooks/guard-games.sh``).

It is run as Claude Code runs it: a process that reads the call and answers with its exit code. Every
name here is made up: the repository is public, and the real register is not in it."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_game_use import COUNTED, KEPT, OPEN, chain, head_of, permit
from tests.test_game_use import PATTERNS as GIVEN
from training.data_prep import game_use

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude/hooks/guard-games.py"
SHELL = ROOT / ".claude/hooks/guard-games.sh"
KEPT_ID, OPEN_ID = KEPT["recording"], OPEN["recording"]
#: Looked up here, before the file system is mocked. The one in Windows' own folder starts another system.
BASH = shutil.which("bash")
if BASH and "system32" in BASH.lower():
    BASH = shutil.which(r"C:\Program Files\Git\bin\bash.exe")


def environment(home: Path, **more) -> dict:
    """This process's, with another home and nothing told about a register but ``more``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GAME_USE_")}
    return env | {"HOME": str(home), "USERPROFILE": str(home)} | more


@pytest.fixture
def ask(tmp_path, real_game_use_guard):
    """``ask(tool, **input)`` is the hook's reason to block, or None."""
    home = tmp_path / "home"
    home.mkdir()
    register = tmp_path / "register.jsonl"

    def write(*rows):
        raw = chain(GIVEN, OPEN, COUNTED, KEPT, *rows)
        register.write_bytes(raw)
        ask.env = environment(
            home, GAME_USE_REGISTER=str(register), GAME_USE_HEAD=head_of(raw)
        )

    def ask(tool, cwd=str(tmp_path), **said):
        call = {"tool_name": tool, "tool_input": said, "cwd": cwd}
        got = subprocess.run(
            [sys.executable, str(HOOK)],
            input=json.dumps(call),
            env=ask.env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert got.returncode in (0, 2), got.stderr
        assert "Traceback" not in got.stderr
        return got.stderr if got.returncode == 2 else None

    write()
    ask.write, ask.home, ask.register = write, home, register
    return ask


@pytest.mark.parametrize(
    "command",
    [
        f"ffprobe /videos/{KEPT_ID}/whole.mp4",
        f"ffprobe {KEPT_ID}/whole.mp4",
        f"ls /videos/{KEPT_ID}",
        f"python tool.py --folder /videos/{KEPT_ID}",
        f"python -c \"open(r'D:\\videos\\{KEPT_ID}\\labels.json')\"",
        f"cat results/{KEPT_ID}.json",
        "ffprobe '/videos/Kept folder/whole.mp4'",
        "ls 'D:\\videos\\kept folder\\'",
        "ffprobe /videos/CAM_20040101_100000.mp4",
        "cp /videos/CAM_20040101_110000_part.mp4 /elsewhere",
        "ls /videos/team_a__2004*",
        "ls /videos/team_a__20*",
        "ls /videos/team_a__2004_vs_K?pt",
        "ls /videos/Kept*/",
        f"cat /videos/{KEPT_ID}__some*",
        "cat /videos/team_a__2005_vs_Nobody*",
        "cp /videos/CAM_20040101_100000*.mp4 /elsewhere",
        "cat /videos/Kept\\ folder/labels.json",
        f"cat /videos/{KEPT_ID.upper()}/labels.json",
        f"cat results/table_{KEPT_ID}-2.json",
        f"cd {KEPT_ID}",
        f"git status && ls -la {KEPT_ID}",
        "Get-Content 'Kept folder'",
        f"cd /videos/{KEPT_ID}/ && ls",
        f"cat /videos/{COUNTED['recording']}/game.json",
        "cat /videos/team_a__2005_vs_Nobody_Wrote_A_Line/game.json",
        # the question beside it does not open the rest of the line
        f"python -m training.data_prep.game_use ask {KEPT_ID}; cat /videos/{KEPT_ID}/a.json",
        f"python -m training.data_prep.game_use ask $(cat /videos/{KEPT_ID}/a.json)",
        f"python -m training.data_prep.game_use ask x < /videos/{KEPT_ID}/a.json",
    ],
)
@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
def test_a_command_on_a_kept_game_is_blocked(ask, tool, command):
    reason = ask(tool, command=command)
    assert reason and "kept for testing" in reason and "HOLDOUT-POLICY" in reason


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        f"ffprobe /videos/{OPEN_ID}/whole.mp4",
        "ffprobe '/videos/Used game folder/whole.mp4'",
        "ffprobe /videos/CAM_20010101_100000.mp4",
        "ls /videos/team_a__2001*",
        f"cd {OPEN_ID} && ls",
        "ls /videos/*",  # says nothing by itself: a limit the policy names
        f"cat results/table_{OPEN_ID}-2.json",
        "uv run pytest tests/test_*.py -k 'kept or trained'",
        # a name that is no path: a message, a search for the word, the question itself
        f"git commit -m 'say why {KEPT_ID} stays closed'",
        f"grep -rn {KEPT_ID} training/docs",
        f"uv run python -m training.data_prep.game_use ask /videos/{KEPT_ID}/whole.mp4",
    ],
)
def test_other_commands_pass(ask, command):
    assert ask("Bash", command=command) is None


def test_a_session_inside_the_folder_of_a_kept_game_runs_nothing(ask, tmp_path):
    inside = tmp_path / KEPT_ID
    assert ask("Bash", cwd=str(inside), command="ls")
    assert ask("Read", cwd=str(inside), file_path="game.json")
    assert ask("Bash", cwd=str(tmp_path / OPEN_ID), command="ls") is None


@pytest.mark.parametrize(
    ("tool", "key"), [("Read", "file_path"), ("Grep", "path"), ("Glob", "path")]
)
def test_a_read_of_a_kept_game_is_blocked(ask, tmp_path, tool, key):
    assert ask(tool, **{key: str(tmp_path / KEPT_ID / "labels.json")})
    assert ask(tool, **{key: str(tmp_path / KEPT_ID)})
    assert ask(tool, **{key: str(tmp_path / OPEN_ID / "labels.json")}) is None


def test_a_record_beside_the_file_says_whose_it_is(ask, tmp_path):
    folder = tmp_path / "a name that says nothing"
    folder.mkdir()
    (folder / "game.json").write_text(json.dumps({"game_id": KEPT_ID}))
    for name in ("table.json", "picture.webp", "notes.pdf", "page.html"):
        (folder / name).write_text("{}")
        assert ask("Read", file_path=str(folder / name))
    (folder / "game.json").write_text(json.dumps({"game_id": OPEN_ID}))
    assert ask("Read", file_path=str(folder / "table.json")) is None
    (folder / "game.json").write_text("not finished")  # a record that tells nothing
    assert ask("Read", file_path=str(folder / "table.json"))


def test_a_link_speaks_for_what_it_leads_to(ask, tmp_path):
    (tmp_path / KEPT_ID).mkdir()
    (tmp_path / KEPT_ID / "table.json").write_text("{}")
    try:
        (tmp_path / "short").symlink_to(tmp_path / KEPT_ID, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot make links")
    assert ask("Read", file_path=str(tmp_path / "short/table.json"))


def test_a_search_by_file_name_is_read_and_one_by_words_is_not(ask):
    assert ask("Glob", pattern=f"**/{KEPT_ID}/*.json")
    assert ask("Grep", pattern="ball", glob=f"{KEPT_ID}/**")
    assert ask("Grep", pattern=f"{KEPT_ID}/whole.mp4") is None


def test_a_set_registered_as_made_from_a_kept_game_is_blocked(ask):
    command = "cat /sets/spare-moments/table.json"
    assert ask("Bash", command=command) is None
    ask.write({"kind": "derived", "name": "spare-moments", "recordings": [KEPT_ID]})
    assert ask("Bash", command=command)


def test_a_permitted_count_opens_its_game_and_no_other(ask):
    path = "ls /videos/{}/"
    assert ask("Bash", command=path.format(COUNTED["recording"]))
    ask.write(permit(COUNTED, "count", "rules/a.md"))
    assert ask("Bash", command=path.format(COUNTED["recording"])) is None
    assert ask("Bash", command=path.format(KEPT_ID))


def test_a_permit_does_not_count_on_a_copy(ask):
    ask.write(permit(COUNTED, "count", "rules/a.md"))
    ask.env["GAME_USE_COPY"] = ask.env.pop("GAME_USE_REGISTER")
    assert ask("Bash", command=f"ls /videos/{COUNTED['recording']}/")
    assert ask("Bash", command=f"ls /videos/{OPEN_ID}/") is None


def test_a_permit_for_something_else_opens_nothing(ask):
    ask.write(permit(KEPT, "prepare", "outline"))
    assert ask("Bash", command=f"ls /videos/{KEPT_ID}/")


def test_a_register_that_cannot_be_read_stops_every_video(ask, tmp_path):
    ask.register.write_bytes(ask.register.read_bytes()[:-20])
    for name in (OPEN_ID, "anything"):
        for ending in ("MP4", "webm", "m4v", "dav"):
            assert "no video" in ask("Bash", command=f"ffprobe {name}.{ending}")
    assert "outside the repository" in ask("Read", file_path=str(tmp_path / "a.json"))
    assert ask("Read", file_path=str(ROOT / "README.md")) is None
    assert ask("Bash", command="git status; cat web/page.ts") is None


def test_a_hook_that_breaks_refuses(ask, tmp_path):
    """Claude Code lets a call go on after any exit code but 2."""
    alone = tmp_path / "a/b/guard-games.py"  # without the guard it needs
    alone.parent.mkdir(parents=True)
    shutil.copy(HOOK, alone)
    for program, call in ((alone, "{}"), (HOOK, "no call")):
        got = subprocess.run(
            [sys.executable, str(program)],
            input=call,
            env=ask.env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert got.returncode == 2 and "was not asked" in got.stderr


def test_a_computer_never_told_of_a_register_is_left_alone(ask):
    ask.env = environment(ask.home)
    assert ask("Bash", command=f"ffprobe /videos/{KEPT_ID}/whole.mp4") is None


def test_the_computer_s_own_note_of_the_register_is_enough(ask):
    """As a computer is set up: ``place.json`` in the home folder and nothing in the environment."""
    note = ask.home / ".soccer-cam/game-use/place.json"
    note.parent.mkdir(parents=True)
    raw = ask.register.read_bytes()
    note.write_text(json.dumps({"register": str(ask.register), "head": head_of(raw)}))
    ask.env = environment(ask.home)
    assert ask("Bash", command=f"ls /videos/{KEPT_ID}/")
    assert ask("Bash", command=f"ls /videos/{OPEN_ID}/") is None


def test_the_hook_is_set_for_every_tool_that_opens_something():
    settings = json.loads((ROOT / ".claude/settings.json").read_bytes())
    tools = [
        set(entry["matcher"].split("|"))
        for entry in settings["hooks"]["PreToolUse"]
        if any("guard-games.sh" in hook["command"] for hook in entry["hooks"])
    ]
    assert tools == [{"Bash", "PowerShell", "Monitor", "Read", "Grep", "Glob"}]
    assert SHELL.exists() and game_use.__file__


@pytest.mark.skipif(not BASH, reason="needs bash")
def test_the_shell_side_hands_the_answer_on(ask, tmp_path):
    def run(command, **more):
        call = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": "/"}
        return subprocess.run(
            [BASH, SHELL.as_posix()],
            input=json.dumps(call),
            env=ask.env | more,
            capture_output=True,
            text=True,
            check=False,
        )

    assert run(f"ls /videos/{OPEN_ID}/").returncode == 0
    blocked = run(f"ls /videos/{KEPT_ID}/")
    assert blocked.returncode == 2 and "kept for testing" in blocked.stderr
    nowhere = {
        "PATH": str(tmp_path)
    }  # no Python: nothing can be asked, so nothing passes
    assert run("git status", **nowhere).returncode == 2
    ask.env = environment(ask.home)
    assert run(f"ls /videos/{KEPT_ID}/").returncode == 0
    note = ask.home / ".soccer-cam/game-use/place.json"
    note.parent.mkdir(parents=True)
    raw = ask.register.read_bytes()
    note.write_text(json.dumps({"register": str(ask.register), "head": head_of(raw)}))
    assert run(f"ls /videos/{KEPT_ID}/").returncode == 2
