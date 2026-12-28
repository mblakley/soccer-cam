"""Windows queue cutover and process-ownership regressions without a GPU."""

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows PowerShell worker"
)
WORKER = Path(__file__).resolve().parents[1] / "training" / "worker" / "sc_worker"
POWERSHELL = ("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8-sig")


def wait_for_file(file, process, timeout=50):
    deadline = time.monotonic() + timeout
    while not file.exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
    assert file.exists(), f"Expected {file.name}; process exit code: {process.poll()}"


def launch_runner(script, config, *, name="test_worker"):
    return subprocess.Popen(
        (*POWERSHELL, "-File", str(script), "-Name", name, "-Config", str(config)),
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=10)


def test_worker_heartbeat_survives_a_locked_status_file(tmp_path):
    status = tmp_path / "runner.status"
    status.write_text("last heartbeat\n", encoding="ascii")
    result = subprocess.run(
        (
            *POWERSHELL,
            "-Command",
            """
            $ErrorActionPreference = 'Stop'
            $rstatus = $env:SC_TEST_HEARTBEAT_STATUS
            $ast = [System.Management.Automation.Language.Parser]::ParseFile(
                $env:SC_TEST_HEARTBEAT_RUNNER, [ref]$null, [ref]$null
            )
            $function = $ast.Find({
                param($node)
                $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Beat'
            }, $true)
            . ([scriptblock]::Create($function.Extent.Text))
            $reader = [IO.File]::Open($rstatus, 'Open', 'Read', 'Read')
            try { Beat 'running during read' }
            finally { $reader.Dispose() }
            if ((Get-Content -LiteralPath $rstatus) -ne 'last heartbeat') { throw 'Locked heartbeat changed' }
            Beat 'running after read'
            if ((Get-Content -LiteralPath $rstatus) -notmatch 'running after read$') { throw 'Next heartbeat is missing' }
            $rstatus = Join-Path (Split-Path -Parent $rstatus) 'missing-parent\runner.status'
            $failed = $false
            try { Beat 'missing parent' } catch { $failed = $true }
            if (!$failed) { throw 'Non-lock write error was suppressed' }
            """,
        ),
        env={
            **os.environ,
            "SC_TEST_HEARTBEAT_STATUS": str(status),
            "SC_TEST_HEARTBEAT_RUNNER": str(WORKER / "queue_runner.ps1"),
        },
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "scenario",
    (
        "same-name",
        "same-name-new-action",
        "legacy",
        "surviving-child",
        "late-grandchild",
        "not-ready",
        "late-job",
        "legacy-pending",
        "unreadable",
        "dry-run",
    ),
)
def test_handover_transaction(tmp_path, scenario):
    harness = Path(__file__).with_name("powershell") / "worker_handover.ps1"
    result = subprocess.run(
        (
            *POWERSHELL,
            "-File",
            str(harness),
            "-Root",
            str(tmp_path),
            "-WorkerSource",
            str(WORKER),
            "-Scenario",
            scenario,
        ),
        capture_output=True,
        text=True,
        timeout=35,
    )
    log_path = tmp_path / "runner" / "handover.log"
    diagnostics = (
        f"exit {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert log_path.is_file(), f"Missing handover log\n{diagnostics}"
    assert result.returncode == 0, diagnostics + log_path.read_text(
        encoding="utf-8-sig"
    )
    assert f"PASS {scenario}" in result.stdout, diagnostics


@pytest.mark.parametrize(
    "scenario", ("remote-drive", "local", "redeploy", "no-killmatch")
)
def test_deploy_dry_run_plan(tmp_path, scenario):
    """A worker root on a drive only the worker has (the server's G:) deploys from this PC; a
    first install's dry run creates the new queue's empty dirs so the handover can read them,
    but only after every check has passed."""
    harness = Path(__file__).with_name("powershell") / "deploy_gatequeue.ps1"
    command = [*POWERSHELL, "-File", str(harness), "-Scenario", scenario]
    command += ["-Deploy", str(WORKER.parent / "deploy_worker.ps1")]
    command += ["-LocalRoot", str(tmp_path / "gpuq")]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert f"PASS deploy-{scenario}" in result.stdout, result.stdout


@pytest.mark.parametrize(
    "config_text",
    (
        None,
        "{broken",
        '{"queues":[]}',
        '{"queues":[{"name":"test_worker","guard":{}}]}',
    ),
)
def test_runner_refuses_missing_or_invalid_config(tmp_path, config_text):
    config = tmp_path / "worker.json"
    if config_text is not None:
        config.write_text(config_text, encoding="utf-8")
    result = subprocess.run(
        (
            *POWERSHELL,
            "-File",
            str(WORKER / "queue_runner.ps1"),
            "-Name",
            "test_worker",
            "-Config",
            str(config),
        ),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2, result.stderr
    assert "REFUSES to start" in result.stderr


@pytest.mark.parametrize(
    "window",
    [
        False,
        None,
        [],
        "",
        {},
        {"days": "Monday", "open": "07:00", "close": "14:30"},
        {"days": [], "open": "07:00", "close": "14:30"},
        {"days": ["Monday"], "open": "21:00", "close": "07:00"},
    ],
)
def test_runner_refuses_malformed_window(tmp_path, window):
    queue = tmp_path / "queue"
    config = tmp_path / "worker.json"
    write_json(config, worker_config(tmp_path, window=window))
    process = launch_runner(WORKER / "queue_runner.ps1", config)
    try:
        assert process.wait(timeout=8) == 2
        assert not (queue / "runner.ready").exists()
        assert "window for test_worker is invalid" in (queue / "runner.log").read_text()
    finally:
        stop_process(process)


def worker_config(tmp_path, **options):
    return {
        "queues": [
            {
                "name": "test_worker",
                "queue": str(tmp_path / "queue"),
                "logs": str(tmp_path / "logs"),
                "min_free_gb": 0,
                **options,
            }
        ]
    }


def test_paused_runner_refuses_readiness_without_initial_guard_poll(tmp_path):
    for name in ("queue_runner.ps1", "process_tree.ps1"):
        shutil.copyfile(WORKER / name, tmp_path / name)
    (tmp_path / "game_detect.ps1").write_text(
        "function Get-ActiveGame { throw 'fixture GPU poll failure' }", encoding="ascii"
    )
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "handover.pause").touch()
    config = tmp_path / "worker.json"
    write_json(
        config,
        worker_config(
            tmp_path, guard={"beacon_file": "unused", "beacon_task": "unused"}
        ),
    )
    process = launch_runner(tmp_path / "queue_runner.ps1", config)
    try:
        assert process.wait(timeout=8) == 2
        assert not (queue / "runner.ready").exists()
        assert not (queue / "runner.status").exists()
        assert "initial guard poll failed" in (queue / "runner.log").read_text()
    finally:
        stop_process(process)


def test_runner_enforces_job_fields_and_one_process_per_queue(tmp_path):
    if datetime.now().strftime("%H:%M") >= "23:54":
        pytest.skip("Window fixtures need five minutes before midnight")
    queue = tmp_path / "queue"
    pending = queue / "pending"
    pending.mkdir(parents=True)
    config = tmp_path / "worker.json"
    window = {
        "days": [datetime.now().strftime("%A")],
        "open": "00:00",
        "close": "23:59",
    }
    options = {
        "queue": str(queue),
        "logs": str(tmp_path / "logs"),
        "min_free_gb": 0,
        "window": window,
    }
    alias = dict(
        options,
        name="other_worker",
        queue=str(queue.parent / "unused" / ".." / "QUEUE"),
    )
    write_json(config, {"queues": [dict(options, name="test_worker"), alias]})
    write_json(
        pending / "001_bad_time.json",
        {"cmd": "exit 0", "est_min": 1, "not_before": "yesterdayish"},
    )
    write_json(pending / "002_missing_minutes.json", {"cmd": "exit 0"})
    write_json(
        pending / "003_good_job.json",
        {"cmd": "echo streamed", "est_min": 1, "desc": "café"},
    )
    process = launch_runner(WORKER / "queue_runner.ps1", config)
    try:
        wait_for_file(queue / "runner.ready", process)
        duplicate = launch_runner(
            WORKER / "queue_runner.ps1", config, name="other_worker"
        )
        try:
            assert duplicate.wait(timeout=15) == 2
        finally:
            stop_process(duplicate)
        wait_for_file(queue / "done" / "003_good_job.json", process)
        for job, error in [
            ("001_bad_time", "invalid not_before"),
            ("002_missing_minutes", "requires positive est_min"),
        ]:
            reason = json.loads(
                (queue / "failed" / f"{job}.result.json").read_text(
                    encoding="utf-8-sig"
                )
            )
            assert error in reason["result"]
        assert "streamed" in (tmp_path / "logs" / "003_good_job.log").read_text()
        assert "café" in (queue / "done" / "003_good_job.json").read_text(
            encoding="utf-8-sig"
        )
    finally:
        stop_process(process)


def test_runner_closes_stale_process_before_releasing_running_job(tmp_path):
    queue = tmp_path / "queue"
    running = queue / "running"
    running.mkdir(parents=True)
    config = tmp_path / "worker.json"
    write_json(
        config,
        {
            "queues": [
                {
                    "name": "test_worker",
                    "queue": str(queue),
                    "logs": str(tmp_path / "logs"),
                    "min_free_gb": 0,
                }
            ]
        },
    )
    write_json(running / "001_old.json", {"cmd": "exit 0"})
    sleeping = subprocess.Popen(
        (*POWERSHELL, "-Command", "Start-Sleep -Seconds 120"),
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        creation = subprocess.check_output(
            (
                *POWERSHELL,
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={sleeping.pid}').CreationDate.ToUniversalTime().Ticks",
            ),
            text=True,
            timeout=20,
        ).strip()
        write_json(
            running / "001_old.json.pid", [{"pid": sleeping.pid, "created": creation}]
        )
        process = launch_runner(WORKER / "queue_runner.ps1", config)
        try:
            wait_for_file(queue / "failed" / "001_old.json", process)
            sleeping.wait(timeout=2)
            # Finish moves the job out of running first and only then drops its ownership
            # record (a runner stopping in between must still find the record), so wait
            pid = running / "001_old.json.pid"
            deadline = time.monotonic() + 10
            while pid.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            assert not pid.exists()
        finally:
            stop_process(process)
    finally:
        stop_process(sleeping)


def test_runner_refreshes_game_guard_before_launch(tmp_path):
    for name in ("queue_runner.ps1", "process_tree.ps1"):
        shutil.copyfile(WORKER / name, tmp_path / name)
    # The first poll allows dispatch. A game enters on the fresh prelaunch poll.
    (tmp_path / "game_detect.ps1").write_text(
        "function Get-ActiveGame { $script:pollCount++; if ($script:pollCount -gt 1) { 'fixture game' } }\n",
        encoding="ascii",
    )
    queue = tmp_path / "queue"
    pending = queue / "pending"
    pending.mkdir(parents=True)
    config = tmp_path / "worker.json"
    write_json(
        config,
        {
            "queues": [
                {
                    "name": "test_worker",
                    "queue": str(queue),
                    "logs": str(tmp_path / "logs"),
                    "min_free_gb": 0,
                    "guard": {"beacon_file": "unused.txt", "beacon_task": "unused"},
                }
            ]
        },
    )
    job = pending / "001_blocked.json"
    write_json(job, {"cmd": "echo must not run"})
    process = launch_runner(tmp_path / "queue_runner.ps1", config)
    try:
        wait_for_file(queue / "runner.status", process)
        assert "paused: game (fixture game)" in (queue / "runner.status").read_text()
        assert job.exists()
        assert not (tmp_path / "logs" / "001_blocked.log").exists()
    finally:
        stop_process(process)


def run_query(config, *extra):
    return subprocess.run(
        (
            *POWERSHELL,
            "-File",
            str(WORKER / "queue_runner.ps1"),
            "-Name",
            "test_worker",
            "-Config",
            str(config),
            "-Startable",
            *extra,
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_yielding_job_is_requeued_behind_the_job_it_yields_to(tmp_path):
    """Exit 75 from a resumable job puts it back in pending without a failure; the job that sorts
    before it runs first. The job decides to yield with the runner's own -Startable query."""
    queue = tmp_path / "queue"
    pending = queue / "pending"
    pending.mkdir(parents=True)
    config = tmp_path / "worker.json"
    write_json(config, worker_config(tmp_path))
    marker = tmp_path / "yielded.marker"
    helper = tmp_path / "long_job.ps1"
    query = (
        "& powershell -NoProfile -ExecutionPolicy Bypass -File $env:SC_QUEUE_RUNNER "
        "-Name $env:SC_QUEUE_NAME -Config $env:SC_QUEUE_CONFIG -Startable -Before $env:SC_QUEUE_JOB"
    )
    helper.write_text(
        "\n".join(
            (
                f"$urgent = '{pending / '001_urgent.json'}'",
                f"if (-not (Test-Path '{marker}')) {{",
                f"  New-Item -ItemType File '{marker}' | Out-Null",
                '  \'{"cmd": "echo urgent ran", "desc": "urgent"}\' | Set-Content "$urgent.tmp"',
                '  Move-Item "$urgent.tmp" $urgent',
                f"  {query}",
                "  if ($LASTEXITCODE -eq 0) { exit 75 }",
                "  exit 9",
                "}",
                query,
                "if ($LASTEXITCODE -ne 1) { exit 8 }",
                "'long job finished'",
            )
        ),
        encoding="utf-8",
    )
    write_json(
        pending / "002_long.json",
        {
            "cmd": f'powershell -NoProfile -ExecutionPolicy Bypass -File "{helper}"',
            "desc": "long",
            "resumable": True,
        },
    )
    process = launch_runner(WORKER / "queue_runner.ps1", config)
    try:
        wait_for_file(queue / "done" / "002_long.json", process, timeout=60)
    finally:
        stop_process(process)
    events = [
        line.split(" ", 2)[2]
        for line in (queue / "runner.log").read_text().splitlines()
        if "runner START" not in line
    ]
    order = [
        e.split(":")[0] + ":" + e.split(":")[1].strip().split(" ")[0] for e in events
    ]
    assert order == [
        "run:002_long.json",
        "requeued:002_long.json",
        "run:001_urgent.json",
        "done:001_urgent.json",
        "run:002_long.json",
        "done:002_long.json",
    ], events
    assert "yielded to 001_urgent, exit 75" in events[1]
    job = json.loads((queue / "done" / "002_long.json").read_text(encoding="utf-8-sig"))
    assert job["requeues"] == 0
    assert "yielded" in job["last_result"]["result"]
    assert not list((queue / "failed").iterdir())
    logs = tmp_path / "logs"
    assert "long job finished" in (logs / "002_long.log").read_text()
    first_attempt = [p for p in logs.glob("002_long.*.log") if p.name != "002_long.log"]
    assert first_attempt and "001_urgent" in first_attempt[0].read_text()


def test_exit_75_from_a_job_that_is_not_resumable_fails_it(tmp_path):
    queue = tmp_path / "queue"
    pending = queue / "pending"
    pending.mkdir(parents=True)
    config = tmp_path / "worker.json"
    write_json(config, worker_config(tmp_path))
    write_json(pending / "001_once.json", {"cmd": "exit 75"})
    process = launch_runner(WORKER / "queue_runner.ps1", config)
    try:
        wait_for_file(queue / "failed" / "001_once.json", process)
    finally:
        stop_process(process)
    result = json.loads(
        (queue / "failed" / "001_once.result.json").read_text(encoding="utf-8-sig")
    )
    assert result["rc"] == 75
    assert not (pending / "001_once.json").exists()


def test_a_job_that_is_gone_at_once_keeps_its_exit_code_and_the_queue_goes_on(tmp_path):
    """The runner is slowed right after a job starts, so every job has ended before it is looked at."""
    scripts = tmp_path / "runner"
    scripts.mkdir()
    for script in WORKER.glob("*.ps1"):
        shutil.copy(script, scripts)
    runner = scripts / "queue_runner.ps1"
    text = runner.read_text(encoding="utf-8")
    lines = text.splitlines()
    (start,) = [i for i, line in enumerate(lines) if line.startswith("  $p = ")]
    lines.insert(start + 1, "  Start-Sleep -Milliseconds 1500")
    runner.write_text("\n".join(lines), encoding="utf-8")
    queue = tmp_path / "queue"
    pending = queue / "pending"
    pending.mkdir(parents=True)
    config = tmp_path / "worker.json"
    write_json(config, worker_config(tmp_path))
    write_json(pending / "001_fails.json", {"cmd": "exit 7"})
    quoted = 'set "WORD=a b!" && cmd /v:off /c "echo %OS% & echo oops 1>&2" && exit 0'
    write_json(pending / "002_quotes.json", {"cmd": quoted})
    process = launch_runner(runner, config)
    try:
        wait_for_file(queue / "done" / "002_quotes.json", process)
    finally:
        stop_process(process)
    result = json.loads(
        (queue / "failed" / "001_fails.result.json").read_text(encoding="utf-8-sig")
    )
    assert result["rc"] == 7
    logs = tmp_path / "logs"
    assert (logs / "002_quotes.log").read_text().strip() == "Windows_NT"
    assert (logs / "002_quotes.log.err").read_text().strip() == "oops"


def test_startable_query_applies_the_dispatch_rules(tmp_path):
    if datetime.now().strftime("%H:%M") >= "23:54":
        pytest.skip("Window fixtures need five minutes before midnight")
    queue = tmp_path / "queue"
    pending = queue / "pending"
    pending.mkdir(parents=True)
    config = tmp_path / "worker.json"
    window = {
        "days": [datetime.now().strftime("%A")],
        "open": "00:00",
        "close": "23:59",
    }
    write_json(config, worker_config(tmp_path, window=window))
    write_json(
        pending / "001_later.json",
        {"cmd": "exit 0", "est_min": 1, "not_before": "2999-01-01T00:00:00"},
    )
    write_json(pending / "002_too_long.json", {"cmd": "exit 0", "est_min": 2000})
    write_json(pending / "003_ok.json", {"cmd": "exit 0", "est_min": 1})
    write_json(
        pending / "004_ok.json", {"cmd": "exit 0", "est_min": 1, "resumable": True}
    )
    write_json(pending / "005_no_estimate.json", {"cmd": "exit 0"})

    result = run_query(config)
    assert (result.returncode, result.stdout.split()) == (0, ["003_ok", "004_ok"]), (
        result.stderr
    )
    for before in ("004_ok", "004_ok.json"):
        result = run_query(config, "-Before", before)
        assert (result.returncode, result.stdout.split()) == (0, ["003_ok"]), (
            result.stderr
        )
    result = run_query(config, "-Before", "003_ok")
    assert (result.returncode, result.stdout.split()) == (1, []), result.stderr

    (queue / "handover.pause").touch()
    result = run_query(config)
    assert (result.returncode, result.stdout.split()) == (1, []), result.stderr
    # The query reads only: no runner files, no new queue dirs, every job where it was.
    assert sorted(p.name for p in queue.iterdir()) == ["handover.pause", "pending"]
    assert len(list(pending.iterdir())) == 5


def test_yield_with_no_earlier_job_backs_off_instead_of_spinning(tmp_path):
    queue = tmp_path / "queue"
    pending = queue / "pending"
    pending.mkdir(parents=True)
    config = tmp_path / "worker.json"
    write_json(config, worker_config(tmp_path))
    write_json(pending / "001_alone.json", {"cmd": "exit 75", "resumable": True})
    process = launch_runner(WORKER / "queue_runner.ps1", config)
    try:
        deadline = time.time() + 50
        while time.time() < deadline and "requeued" not in (
            (queue / "runner.log").read_text()
            if (queue / "runner.log").exists()
            else ""
        ):
            time.sleep(0.5)
        time.sleep(6)  # an immediate restart would have run again by now
    finally:
        stop_process(process)
    log = (queue / "runner.log").read_text()
    assert log.count("run: 001_alone.json") == 1, log
    assert "yielded with no earlier startable job" in log
    job = json.loads((pending / "001_alone.json").read_text(encoding="utf-8-sig"))
    assert datetime.fromisoformat(job["not_before"]) > datetime.now()
    assert job["requeues"] == 0
    assert not list((queue / "failed").iterdir())


def test_handover_expects_the_action_deploy_registers():
    """A same-name redeploy keeps the task's action only if it is what deploy_worker.ps1 registered."""
    fmt = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File"
    lines = {
        name: [
            line.strip()
            for line in (WORKER.parent / name).read_text(encoding="utf-8").splitlines()
            if fmt in line
        ]
        for name in ("deploy_worker.ps1", "sc_worker/handover.ps1")
    }
    deploy = lines["deploy_worker.ps1"]
    handover = lines["sc_worker/handover.ps1"]
    assert len(deploy) == 1 and len(handover) == 1, lines
    template = handover[0].split("' -f")[0].strip("'")
    assert deploy[0].split(" = ", 1)[1].startswith(f"'{template}' -f "), lines
    assert "Register-ScheduledTask" in (WORKER.parent / "deploy_worker.ps1").read_text()
