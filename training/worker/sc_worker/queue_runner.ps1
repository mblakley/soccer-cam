# queue_runner.ps1 - the one job runner for every GPU worker (Windows PowerShell 5.1), unattended.
#
# Configuration is box-local (never in this repository): worker.json beside this script, or -Config.
#   {"root": "<worker root>",                       code exports live in <root>\code\<sha8>\REVISION
#    "queues": [ {"name": "sc_queue_runner", "queue": "<dir>", "logs": "<dir>", "min_free_gb": 1.0,
#                 "window": {"days": ["Monday", ...], "open": "HH:mm", "close": "HH:mm"},  optional
#                 "guard": {"beacon_file": "...", "beacon_task": "...", "ntfy_topic_file": "..."}}  optional
#               ],
#    "task": {"user": "<account>", "logon": "Password"}}     (deploy_worker.ps1)
# One scheduled task per queue entry, named after it, runs: queue_runner.ps1 -Name <entry name>.
#
# Queue: <queue>\{pending,running,done,failed}. A job is a JSON file dropped into pending (write
# NAME.json.tmp, then rename):
#   {"desc": "...", "cmd": "...",                    required; runs as `cmd /c <cmd>`
#    "code_sha": "<full sha>",                      optional; refused unless <root>\code\<sha8>\REVISION holds it
#    "resumable": true,                             optional; the job continues where it stopped when re-run
#    "est_min": 120,                                required for windowed queues; positive minutes
#    "not_before": "<ISO time>"}                    optional; not started before then
# Jobs run one at a time in ordinal name order. Output streams to <logs>\<job>.log (+ .err), with
# PYTHONUNBUFFERED=1 / PYTHONIOENCODING=utf-8; earlier attempts' logs are kept as <job>.<time>.log.
# Exit 0 -> done, anything else -> failed; each run leaves <job>.result.json beside the job file and
# a line in <queue>\runner.log. A failed job is never retried by the runner. Exit 75 from a resumable
# job means "yielded": it goes back to pending unchanged (no failure, no preemption count) and starts
# again in name order, so a startable job that sorts before it runs first (with none, it waits 5 min
# rather than restart at once); exit 75 from a job that is
# not resumable is a failure like any other code. A job in running when
# the runner starts (reboot, kill) has its recorded process tree stopped before it is moved to
# failed as "interrupted", or back to pending if resumable. <queue>\runner.status is the heartbeat.
#
# Memory guard: a job is stopped (its process tree) and failed when available memory stays under
# min_free_gb for 15 s (0 = off; a test-stack queue stops its own stack instead).
# Window (optional): no job starts outside it; at the close a running job is stopped; a resumable
# one goes back to pending until the next opening, any other one is failed ("killed at window end").
# Omit the window property for an unrestricted queue. Configured windows must end on the same
# day. A non-resumable job starts only if est_min x 1.3 fits.
# Guard (optional; a gaming PC): game_detect.ps1 is polled every 20 s. A game stops the running job
# (whole process tree) and puts it back in pending with a cooldown of 15 min x times preempted (max
# 60); after 6 preemptions it goes to failed. No job starts until no game has been seen for 5 min.
#
# Startable query (for a job deciding whether to yield): queue_runner.ps1 -Name <queue> -Startable
# [-Before <job>] [-Config <worker.json>] prints, in name order, the pending jobs the runner could
# start now by its own rules (valid job, not_before passed, inside the window, est_min x 1.3 fits
# what is left of it, no handover pause); -Before keeps only jobs that sort before <job>. Exit 0 if
# it printed any, 1 if none, 2 if the configuration or the query fails. It reads only; it does not take the
# queue or poll the game guard. Every job runs with SC_QUEUE_RUNNER (this script), SC_QUEUE_NAME,
# SC_QUEUE_CONFIG and SC_QUEUE_JOB (its own name) set, so a long resumable job can ask
#   & powershell -NoProfile -File $env:SC_QUEUE_RUNNER -Name $env:SC_QUEUE_NAME -Config $env:SC_QUEUE_CONFIG -Startable -Before $env:SC_QUEUE_JOB
# at a safe point and exit 75 when the answer is 0.
param(
  [string]$Name = 'sc_queue_runner',
  [string]$Config = (Join-Path $PSScriptRoot 'worker.json'),
  [string]$Queue, [string]$Logs, [double]$MinFreeGB = -1,
  [switch]$TestConfigFallback,
  [switch]$Startable, [string]$Before
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'process_tree.ps1')
function Queue-Path([string]$path) { [IO.Path]::GetFullPath($path).TrimEnd('\', '/') }
try {
  if ($TestConfigFallback -and -not (Test-Path -LiteralPath $Config)) {
    if (-not $Queue -or -not $Logs) { throw 'Test fallback needs explicit -Queue and -Logs paths' }
    $cfg = @{ root = Split-Path $Queue }
    $entry = @{ queue = $Queue; logs = $Logs; min_free_gb = 0 }
  } else {
    $cfg = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
    $entries = @($cfg.queues | Where-Object { $_.name -eq $Name })
    if ($entries.Count -ne 1) { throw "expected exactly one queue named $Name" }
    $entry = $entries[0]
    if (-not $entry.queue -or -not $entry.logs) { throw 'queue and logs must be set' }
    if ($Queue -and (Queue-Path $Queue) -ne (Queue-Path $entry.queue)) { throw '-Queue must identify the configured queue' }
    if ($Logs -or $MinFreeGB -ge 0) { throw 'logs and min_free_gb belong in worker.json' }
  }
  $q = Queue-Path $entry.queue
  $Logs = Queue-Path $entry.logs
  if ($MinFreeGB -lt 0) { $MinFreeGB = if ($null -ne $entry.min_free_gb) { [double]$entry.min_free_gb } else { 1.0 } }
  if ([double]::IsNaN($MinFreeGB) -or [double]::IsInfinity($MinFreeGB) -or $MinFreeGB -lt 0) { throw 'invalid min_free_gb' }
  if ($null -ne $entry.guard -and (-not $entry.guard.beacon_file -or -not $entry.guard.beacon_task)) {
    throw 'guard needs beacon_file and beacon_task'
  }
} catch {
  [Console]::Error.WriteLine("runner REFUSES to start: $Config ($($_.Exception.Message))")
  exit 2
}
$root = if ($cfg.root) { $cfg.root } else { Split-Path $q }
if (-not $Startable) {
  foreach ($d in 'pending', 'running', 'done', 'failed') { New-Item -ItemType Directory -Force (Join-Path $q $d) | Out-Null }
  New-Item -ItemType Directory -Force $Logs | Out-Null
}
$rlog = Join-Path $q 'runner.log'
$rstatus = Join-Path $q 'runner.status'
function Note([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Add-Content $rlog }
function Log([string]$m) { Note $m }   # game_detect.ps1 logs through this
function Beat([string]$m) {
  try {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Set-Content -LiteralPath $rstatus
  } catch {
    # A reader holding runner.status must not interrupt the job. Try again on the next beat.
    $cause = $_.Exception.GetBaseException()
    if ($cause -isnot [IO.IOException] -or $cause.HResult -notin 0x80070020,0x80070021) { throw }
  }
}

# --- optional run window -------------------------------------------------------------------------
$W = $null
if ($entry.PSObject.Properties['window']) {
  try {
    $window = $entry.window
    if ($window -isnot [pscustomobject] -or $window.days -isnot [array]) { throw 'expected a window object with a days array' }
    if ($window.open -isnot [string] -or $window.open -notmatch '^([01][0-9]|2[0-3]):[0-5][0-9]$' -or
        $window.close -isnot [string] -or $window.close -notmatch '^([01][0-9]|2[0-3]):[0-5][0-9]$') { throw 'expected HH:mm' }
    $days = @(foreach ($day in $window.days) {
      if ($day -isnot [string] -or $day -notin [Enum]::GetNames([DayOfWeek])) { throw "invalid day $day" }
      [DayOfWeek]$day
    })
    $W = @{ days = $days; open = [TimeSpan]::Parse($window.open); close = [TimeSpan]::Parse($window.close) }
    if (-not $W.days.Count -or $W.close -le $W.open) { throw 'empty or overnight window' }
  } catch {
    $message = "runner REFUSES to start: worker.json window for $Name is invalid ($_)"
    if (-not $Startable) { Note $message }
    [Console]::Error.WriteLine($message)
    exit 2
  }
}
function In-Window([datetime]$t) {
  if (-not $W) { return $true }
  return ($W.days -contains $t.DayOfWeek) -and $t -ge $t.Date.Add($W.open) -and $t -lt $t.Date.Add($W.close)
}
function Window-Close([datetime]$t) { if ($W) { $t.Date.Add($W.close) } else { [datetime]::MaxValue } }
function Next-Open([datetime]$t) {
  $d = $t.Date
  if ($t -ge $d.Add($W.open)) { $d = $d.AddDays(1) }
  foreach ($i in 1..8) { if ($W.days -contains $d.DayOfWeek) { break }; $d = $d.AddDays(1) }
  return $d.Add($W.open)
}

# --- which pending jobs could start now (the dispatch rule, shared with -Startable) ----------------
$SAFETY = 1.3
function Read-Job($path) { try { Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $null } }
function Get-Candidates([datetime]$now) {
  # Pending jobs in ordinal name order (Sort-Object is culture-aware: '0115_' vs '011_' sorted
  # unexpectedly). A job with a problem is refused when reached; a waiting one is skipped for now.
  $pending = Join-Path $q 'pending'
  if (-not (Test-Path -LiteralPath $pending)) { return }
  $ordered = [System.Collections.Generic.List[object]]::new()
  foreach ($c in @(Get-ChildItem $pending -Filter *.json -File | Where-Object { $_.Name -notlike '*.result.json' })) { $ordered.Add($c) }
  $ordered.Sort([Comparison[object]] { param($a, $b) [string]::CompareOrdinal($a.Name, $b.Name) })
  foreach ($c in $ordered) {
    $j = Read-Job $c.FullName
    $nb = [datetime]::MinValue
    $problem = $null
    $wait = $false
    if (-not $j -or -not $j.cmd) { $problem = 'no cmd or invalid JSON' }
    elseif ($null -ne $j.not_before -and -not [datetime]::TryParse("$($j.not_before)", [ref]$nb)) { $problem = 'invalid not_before' }
    elseif ($W) {
      $minutes = $j.est_min -as [double]
      if ($null -eq $minutes -or $minutes -le 0 -or [double]::IsInfinity($minutes) -or [double]::IsNaN($minutes)) { $problem = 'windowed queue requires positive est_min' }
      elseif (-not $j.resumable -and $minutes * $SAFETY -gt ($W.close - $W.open).TotalMinutes) { $problem = 'estimated duration exceeds the run window' }
      elseif (-not $j.resumable -and $minutes * $SAFETY -gt ((Window-Close $now) - $now).TotalMinutes) { $wait = $true }
    }
    if (-not $problem -and $nb -gt $now) { $wait = $true }
    [pscustomobject]@{ file = $c; problem = $problem; startable = -not $problem -and -not $wait }
  }
}

if ($Startable) {
  try {
    $now = Get-Date
    $names = @()
    if ((In-Window $now) -and -not (Test-Path -LiteralPath (Join-Path $q 'handover.pause'))) {
      $cutoff = if ($Before -and $Before -notlike '*.json') { "$Before.json" } else { $Before }
      $names = @(Get-Candidates $now | Where-Object {
        $_.startable -and (-not $cutoff -or [string]::CompareOrdinal($_.file.Name, $cutoff) -lt 0)
      } | ForEach-Object { $_.file.BaseName })
    }
  } catch {
    [Console]::Error.WriteLine("startable query failed: $_")
    exit 2
  }
  $names
  exit $(if ($names.Count) { 0 } else { 1 })
}

$sha256 = [Security.Cryptography.SHA256]::Create()
try { $queueKey = [Convert]::ToBase64String($sha256.ComputeHash([Text.Encoding]::UTF8.GetBytes($q.ToUpperInvariant()))) }
finally { $sha256.Dispose() }
$mutex = New-Object System.Threading.Mutex($false, "Global\sc-queue-$queueKey")
try { $ownsQueue = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $ownsQueue = $true }
if (-not $ownsQueue) { [Console]::Error.WriteLine("queue already has a runner: $q"); exit 2 }

# --- optional game guard -------------------------------------------------------------------------
$G = $null
if ($entry -and $entry.guard) {
  $G = $entry.guard
  $GD_BEACON = "$($G.beacon_file)"; $GD_BEACON_TASK = "$($G.beacon_task)"; $GD_NTFY_FILE = "$($G.ntfy_topic_file)"
  . (Join-Path $PSScriptRoot 'game_detect.ps1')
}
$GUARD_POLL_S = 20; $RESUME_AFTER_MIN = 5
$COOLDOWN_MIN = 15; $COOLDOWN_MAX_MIN = 60; $MAX_REQUEUES = 6
$YIELD_EXIT = 75   # EX_TEMPFAIL: a resumable job stepped aside; requeue it, not a failure
$YIELD_BACKOFF_MIN = 5   # a yield with no earlier startable job waits this long, instead of restarting at once
$lastGameSeen = [datetime]::MinValue
$lastGuardPoll = [datetime]::MinValue
$script:game = $null
function Poll-Guard([switch]$Fresh) {
  # Use a fresh check before launch. Keep the normal sampling interval during a job.
  if (-not $G) { return $null }
  if (-not $Fresh -and ((Get-Date) - $lastGuardPoll).TotalSeconds -lt $GUARD_POLL_S) { return $script:game }
  $script:lastGuardPoll = Get-Date
  $script:game = Get-ActiveGame
  if ($script:game) { $script:lastGameSeen = Get-Date }
  return $script:game
}

function Finish($item, [string]$to, [hashtable]$res) {
  $res | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $q "$to\$($item.BaseName).result.json")
  Move-Item $item.FullName (Join-Path $q "$to\$($item.Name)") -Force
  if (Test-Path -LiteralPath "$($item.FullName).pid") { Remove-Item -LiteralPath "$($item.FullName).pid" }
}
function Requeue($item, $job, [datetime]$notBefore, [int]$requeues, [string]$why, [hashtable]$res) {
  # back to pending in the same form, not before $notBefore
  $job | Add-Member -NotePropertyName not_before -NotePropertyValue $notBefore.ToString('s') -Force
  $job | Add-Member -NotePropertyName requeues -NotePropertyValue $requeues -Force
  $job | Add-Member -NotePropertyName last_result -NotePropertyValue ([pscustomobject]$res) -Force   # not a file: pending\ holds jobs only
  $job | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $q "pending\$($item.Name).tmp")
  Move-Item (Join-Path $q "pending\$($item.Name).tmp") (Join-Path $q "pending\$($item.Name)") -Force
  Remove-Item $item.FullName -Force
  if (Test-Path -LiteralPath "$($item.FullName).pid") { Remove-Item -LiteralPath "$($item.FullName).pid" }
  Note "requeued: $($item.Name) ($why), not before $($notBefore.ToString('ddd HH:mm'))"
}
function Ntfy-Maybe($t, $b) { if ($G) { Ntfy $t $b } }
function Write-Ownership([string]$path, $identities) {
  ConvertTo-Json -InputObject @($identities) -Compress | Set-Content -LiteralPath "$path.tmp" -Encoding UTF8
  Move-Item -LiteralPath "$path.tmp" -Destination $path -Force
}
function Recover-Ownership($item) {
  $record = "$($item.FullName).pid"
  if (-not (Test-Path -LiteralPath $record)) {
    throw "ownership record missing for $($item.Name); verify no job process remains before clearing running"
  }
  $owners = @((Get-Content -LiteralPath $record -Raw -Encoding UTF8 | ConvertFrom-Json))
  if (-not $owners.Count -or @($owners | Where-Object { $_.pid -le 0 -or $_.created -notmatch '^[0-9]+$' }).Count) {
    throw "invalid ownership record for $($item.Name); verify no job process remains before clearing running"
  }
  Stop-WorkerTree $owners
}

foreach ($stale in Get-ChildItem (Join-Path $q 'running') -Filter *.json) {
  if ($stale.Name -like '*.result.json') { continue }
  Recover-Ownership $stale
  $j = Read-Job $stale.FullName
  if ($j -and $j.resumable) {
    Requeue $stale $j (Get-Date) ([int]$j.requeues) 'interrupted (resumable)' @{ job = $stale.Name; result = 'interrupted; requeued (resumable)'; noted = (Get-Date).ToString('o') }
  } else {
    Note "interrupted: $($stale.Name) (was running when the runner stopped)"
    Finish $stale 'failed' @{ job = $stale.Name; result = 'interrupted'; noted = (Get-Date).ToString('o') }
  }
}
# The paused startup heartbeat authorizes handover. Confirm guard access before advertising
# readiness, even outside an allowed window or while handover.pause prevents dispatch.
try { $null = Poll-Guard -Fresh }
catch {
  $message = "runner REFUSES to start: initial guard poll failed ($_)"
  Note $message
  [Console]::Error.WriteLine($message)
  exit 2
}
Note "runner START pid $PID ($Name; queue $q; guard $([bool]$G))"
$runnerProcess = (Get-WorkerProcesses) | Where-Object ProcessId -eq $PID | Select-Object -First 1
if (-not $runnerProcess) { throw 'Could not verify runner process identity' }
Write-Ownership (Join-Path $q 'runner.ready') @(Get-ProcessIdentity $runnerProcess)
$handoverPause = Join-Path $q 'handover.pause'

while ($true) {
  if (Test-Path -LiteralPath $handoverPause) { Beat 'paused: handover'; Start-Sleep 1; continue }
  $now = Get-Date
  $game = Poll-Guard
  if ($game) { Beat "paused: game ($game)"; Start-Sleep 5; continue }
  if ($G -and ($now - $lastGameSeen).TotalMinutes -lt $RESUME_AFTER_MIN) { Beat 'paused: game-free cooldown'; Start-Sleep 5; continue }
  if (-not (In-Window $now)) { Beat "paused: outside the run window (opens $((Next-Open $now).ToString('ddd HH:mm')))"; Start-Sleep 30; continue }
  $cands = @(Get-Candidates $now)
  # the first job that is startable or has a problem (refused below); waiting ones are skipped
  $pick = $cands | Where-Object { $_.problem -or $_.startable } | Select-Object -First 1
  if (-not $pick) { Beat "idle: $($cands.Count) pending, none startable"; Start-Sleep $(if ($cands.Count) { 15 } else { 30 }); continue }
  $next = $pick.file
  $problem = $pick.problem
  $dest = Join-Path $q "running\$($next.Name)"
  try { Move-Item $next.FullName $dest -ErrorAction Stop } catch { Start-Sleep 5; continue }
  $item = Get-Item -LiteralPath $dest
  $start = Get-Date
  $job = Read-Job $item.FullName
  if ($problem -or -not $job -or -not $job.cmd) {
    if (-not $problem) { $problem = 'no cmd or invalid JSON' }
    Note "refused: $($item.Name): $problem"
    Finish $item 'failed' @{ job = $item.Name; result = "refused: $problem" }
    continue
  }
  if ($job.code_sha) {
    $sha = "$($job.code_sha)".ToLower()
    $revf = Join-Path $root "code\$($sha.Substring(0, [math]::Min(8, $sha.Length)))\REVISION"
    $rev = if (Test-Path $revf) { (Get-Content $revf -Raw).Trim().ToLower() } else { '' }
    if ($sha.Length -lt 8 -or $rev -ne $sha) {
      Note "refused: $($item.Name) code_sha $sha, $revf holds '$rev'"
      Finish $item 'failed' @{ job = $item.Name; result = "refused: code $sha not staged (${revf}: '$rev')" }
      continue
    }
  }
  $game = Poll-Guard -Fresh
  if ($game -or ($G -and ((Get-Date) - $lastGameSeen).TotalMinutes -lt $RESUME_AFTER_MIN) -or
      -not (In-Window (Get-Date)) -or (Test-Path -LiteralPath $handoverPause)) {
    Move-Item -LiteralPath $item.FullName -Destination $next.FullName
    Start-Sleep 1
    continue
  }
  $log = Join-Path $Logs "$($item.BaseName).log"
  foreach ($f in $log, "$log.err") {
    if (Test-Path $f) { Move-Item $f ($f -replace '\.log', ".$((Get-Item $f).LastWriteTime.ToString('yyyyMMdd-HHmmss')).log") -Force }
  }
  Note "run: $($item.Name): $($job.desc)"
  # Streaming: child Python flushes per line, and cmd.exe hands the log files to the child as its own
  # stdout/stderr (no PowerShell buffering in between), so the log grows live.
  $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
  # What a job needs to ask this runner's -Startable query (see the header).
  $env:SC_QUEUE_RUNNER = $PSCommandPath; $env:SC_QUEUE_NAME = $Name
  $env:SC_QUEUE_CONFIG = [IO.Path]::GetFullPath($Config); $env:SC_QUEUE_JOB = $item.BaseName
  # Not Start-Process: it opens the process only after it runs, so a job that ends at once lost its start
  # time and exit code and stopped the runner. Process.Start keeps the handle it was created with. The command
  # and the log names travel as variables that the outer cmd.exe expands after parsing (/v:on), so the
  # inner one gets the job's text unchanged.
  $env:SC_QUEUE_CMD = $job.cmd; $env:SC_QUEUE_OUT = $log; $env:SC_QUEUE_ERR = "$log.err"
  $startInfo = New-Object Diagnostics.ProcessStartInfo $env:ComSpec,
    '/d /v:on /c cmd.exe /c !SC_QUEUE_CMD! 1>"!SC_QUEUE_OUT!" 2>"!SC_QUEUE_ERR!"'
  $startInfo.UseShellExecute = $false
  $p = [Diagnostics.Process]::Start($startInfo)
  # Win32_Process stores process creation time at microsecond precision.
  $ticks = $p.StartTime.ToUniversalTime().Ticks
  $owner = [pscustomobject]@{ pid = $p.Id; created = ($ticks - $ticks % 10).ToString() }
  $record = "$($item.FullName).pid"
  $owners = @($owner)
  $close = Window-Close $start
  $low = 0; $oom = $null; $stop = $null
  try {
    $owners = @(Get-WorkerTree (Get-WorkerProcesses) $owners)
    Write-Ownership $record $owners
    while (-not $p.WaitForExit(5000)) {
      Beat "running: $($item.Name) since $($start.ToString('HH:mm'))"
      if ($MinFreeGB -gt 0) {
        $avail = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableBytes / 1GB
        if ($avail -lt $MinFreeGB) { $low++ } else { $low = 0 }
        if ($low -ge 3) { $oom = [math]::Round($avail, 2); $stop = 'memory'; Note "low memory: $($item.Name) stopped, $oom GB available (guard $MinFreeGB GB)" }
      }
      if (-not $stop -and (Get-Date) -ge $close) { $stop = 'window' }
      if (-not $stop) { $g = Poll-Guard; if ($g) { $stop = "game:$g" } }
      $owners = @(Get-WorkerTree (Get-WorkerProcesses) $owners)
      Write-Ownership $record $owners
      if ($stop) { break }
    }
  } finally {
    # A wrapper or a monitor can exit before its child. Verify the tree has stopped.
    Stop-WorkerTree $owners
  }
  $rc = $p.ExitCode
  $min = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
  $res = @{ job = $item.Name; desc = $job.desc; rc = $rc; minutes = $min; started = $start.ToString('o'); log = $log }
  if ($stop -like 'game:*') {
    $today = (Get-Date).ToString('yyyy-MM-dd')
    $n = if ($job.preempted_on -eq $today) { 1 + [int]$job.requeues } else { 1 }
    $job | Add-Member -NotePropertyName preempted_on -NotePropertyValue $today -Force
    $res.result = "stopped: $($stop.Substring(5)) started (preemption $n)"
    if ($n -ge $MAX_REQUEUES) {
      Note "preempted $n times: $($item.Name) -> failed"
      Finish $item 'failed' $res
      Ntfy-Maybe 'queue job FAILED' "$env:COMPUTERNAME`: $($job.desc) preempted $n times - moved to failed"
    } else {
      $wait = [math]::Min($COOLDOWN_MIN * $n, $COOLDOWN_MAX_MIN)
      Note "PAUSED for $($stop.Substring(5)): $($item.Name) stopped after $min min"
      Requeue $item $job (Get-Date).AddMinutes($wait) $n "game $($stop.Substring(5)), preempted $n times" $res
      Ntfy-Maybe 'training paused' "$env:COMPUTERNAME`: $($stop.Substring(5)) started - $($job.desc) requeued, resumes after $wait game-free min"
    }
    continue
  }
  if ($stop -eq 'window') {
    if ($job.resumable) {
      $res.result = 'paused at the window end (resumable)'
      Requeue $item $job (Next-Open (Get-Date)) 0 'window end' $res
    } else {
      $res.result = 'killed at window end'
      Note "failed: $($item.Name) killed at the window end after $min min"
      Finish $item 'failed' $res
    }
    continue
  }
  if ($rc -eq $YIELD_EXIT -and $null -eq $oom -and $job.resumable) {
    # Stepped aside for a job that sorts before it: back to pending as it was, no failure and no
    # preemption count; name order decides what starts next. With no such job, a restart now would
    # just yield again, so it waits YIELD_BACKOFF_MIN instead of spinning.
    $now = Get-Date
    $earlier = @(Get-Candidates $now | Where-Object { $_.startable -and [string]::CompareOrdinal($_.file.Name, $item.Name) -lt 0 })
    $res.result = "yielded (exit $YIELD_EXIT); requeued"
    if ($earlier.Count) {
      Requeue $item $job $now ([int]$job.requeues) "yielded to $($earlier[0].file.BaseName), exit $YIELD_EXIT after $min min" $res
    } else {
      Requeue $item $job $now.AddMinutes($YIELD_BACKOFF_MIN) ([int]$job.requeues) "yielded with no earlier startable job, exit $YIELD_EXIT after $min min; backing off" $res
    }
    continue
  }
  $to = if ($rc -eq 0 -and $null -eq $oom) { 'done' } else { 'failed' }
  Note "$to`: $($item.Name) rc=$rc after $min min"
  if ($null -ne $oom) { $res.result = "stopped: low memory ($oom GB available)" }
  Finish $item $to $res
  if ($to -eq 'failed') { Ntfy-Maybe 'queue job FAILED' "$env:COMPUTERNAME`: $($item.Name) rc=$rc - moved to failed" }
}
