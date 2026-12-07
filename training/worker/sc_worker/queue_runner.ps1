# queue_runner.ps1 - the one job runner for every GPU worker (Windows PowerShell 5.1), unattended.
#
# Configuration is box-local (never in this repository): worker.json beside this script, or -Config.
#   {"root": "<worker root>",                       code exports live in <root>\code\<sha8>\REVISION
#    "queues": [ {"name": "sc_queue_runner", "queue": "<dir>", "logs": "<dir>", "min_free_gb": 1.0,
#                 "window": {"days": ["Monday", ...], "open": "HH:mm", "close": "HH:mm"},  optional
#                 "guard": {"beacon_file": "...", "beacon_task": "...", "ntfy_topic_file": "..."}}  optional
#               ],
#    "task": {"user": "<account>", "logon": "Password" | "Interactive"}}     (deploy_worker.ps1)
# One scheduled task per queue entry, named after it, runs: queue_runner.ps1 -Name <entry name>.
#
# Queue: <queue>\{pending,running,done,failed}. A job is a JSON file dropped into pending (write
# NAME.json.tmp, then rename):
#   {"desc": "...", "cmd": "...",                    required; runs as `cmd /c <cmd>`
#    "code_sha": "<full sha>",                      optional; refused unless <root>\code\<sha8>\REVISION holds it
#    "resumable": true,                             optional; the job continues where it stopped when re-run
#    "est_min": 120,                                optional; with a window: start only if it fits
#    "not_before": "<ISO time>"}                    optional; not started before then
# Jobs run one at a time in ordinal name order. Output streams to <logs>\<job>.log (+ .err), with
# PYTHONUNBUFFERED=1 / PYTHONIOENCODING=utf-8; earlier attempts' logs are kept as <job>.<time>.log.
# Exit 0 -> done, anything else -> failed; each run leaves <job>.result.json beside the job file and
# a line in <queue>\runner.log. A failed job is never retried by the runner. A job in running when
# the runner starts (reboot, kill) goes to failed as "interrupted", unless it is resumable: then
# back to pending. <queue>\runner.status is rewritten every poll (heartbeat).
#
# Memory guard: a job is stopped (its process tree) and failed when available memory stays under
# min_free_gb for 15 s (0 = off; a test-stack queue stops its own stack instead).
# Window (optional): no job starts outside it; at the close a running job is stopped; a resumable
# one goes back to pending until the next opening, any other one is failed ("killed at window end").
# A job that is not resumable starts only if est_min x 1.3 fits before the close.
# Guard (optional; a gaming PC): game_detect.ps1 is polled every 20 s. A game stops the running job
# (whole process tree) and puts it back in pending with a cooldown of 15 min x times preempted (max
# 60); after 6 preemptions it goes to failed. No job starts until no game has been seen for 5 min.
param(
  [string]$Name = 'sc_queue_runner',
  [string]$Config = (Join-Path $PSScriptRoot 'worker.json'),
  [string]$Queue, [string]$Logs, [double]$MinFreeGB = -1   # overrides (tests); else worker.json
)
$ErrorActionPreference = 'Continue'
$cfg = $null
if (Test-Path $Config) { $cfg = Get-Content $Config -Raw | ConvertFrom-Json }
$entry = $null
if ($cfg) { $entry = @($cfg.queues | Where-Object { $_.name -eq $Name })[0] }
if (-not $Queue) { $Queue = if ($entry) { $entry.queue } else { 'C:\sc-worker\queue' } }
if (-not $Logs) { $Logs = if ($entry -and $entry.logs) { $entry.logs } else { 'C:\sc-worker\logs' } }
if ($MinFreeGB -lt 0) { $MinFreeGB = if ($entry -and $null -ne $entry.min_free_gb) { [double]$entry.min_free_gb } else { 1.0 } }
$root = if ($cfg -and $cfg.root) { $cfg.root } else { Split-Path $Queue }
$q = $Queue
foreach ($d in 'pending', 'running', 'done', 'failed') { New-Item -ItemType Directory -Force (Join-Path $q $d) | Out-Null }
New-Item -ItemType Directory -Force $Logs | Out-Null
$rlog = Join-Path $q 'runner.log'
$rstatus = Join-Path $q 'runner.status'
function Note([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Add-Content $rlog }
function Log([string]$m) { Note $m }   # game_detect.ps1 logs through this
function Beat([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Set-Content $rstatus }

$mutex = New-Object System.Threading.Mutex($false, "Global\$Name")
if (-not $mutex.WaitOne(0)) { exit 0 }

# --- optional run window -------------------------------------------------------------------------
$W = $null
if ($entry -and $entry.window) {
  try {
    $W = @{ days = @($entry.window.days | ForEach-Object { [DayOfWeek]"$_" })
            open = [TimeSpan]::Parse("$($entry.window.open)"); close = [TimeSpan]::Parse("$($entry.window.close)") }
    if (-not $W.days.Count -or $W.close -le $W.open) { throw 'empty window' }
  } catch { Note "runner REFUSES to start: worker.json window for $Name is invalid ($_)"; exit 2 }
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

# --- optional game guard -------------------------------------------------------------------------
$G = $null
if ($entry -and $entry.guard) {
  $G = $entry.guard
  $GD_BEACON = "$($G.beacon_file)"; $GD_BEACON_TASK = "$($G.beacon_task)"; $GD_NTFY_FILE = "$($G.ntfy_topic_file)"
  . (Join-Path $PSScriptRoot 'game_detect.ps1')
}
$GUARD_POLL_S = 20; $RESUME_AFTER_MIN = 5
$COOLDOWN_MIN = 15; $COOLDOWN_MAX_MIN = 60; $MAX_REQUEUES = 6
$SAFETY = 1.3
$lastGameSeen = [datetime]::MinValue
$lastGuardPoll = [datetime]::MinValue
$script:game = $null
function Poll-Guard {
  # returns the active game (or $null); at most every $GUARD_POLL_S seconds
  if (-not $G) { return $null }
  if (((Get-Date) - $lastGuardPoll).TotalSeconds -lt $GUARD_POLL_S) { return $script:game }
  $script:lastGuardPoll = Get-Date
  $script:game = Get-ActiveGame
  if ($script:game) { $script:lastGameSeen = Get-Date }
  return $script:game
}

function Stop-Tree([int]$procId) {
  & taskkill.exe /T /F /PID $procId 2>&1 | Out-Null
  Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
}
function Finish($item, [string]$to, [hashtable]$res) {
  $res | ConvertTo-Json | Set-Content (Join-Path $q "$to\$($item.BaseName).result.json")
  Move-Item $item.FullName (Join-Path $q "$to\$($item.Name)") -Force
}
function Requeue($item, $job, [datetime]$notBefore, [int]$requeues, [string]$why, [hashtable]$res) {
  # back to pending in the same form, not before $notBefore
  $job | Add-Member -NotePropertyName not_before -NotePropertyValue $notBefore.ToString('s') -Force
  $job | Add-Member -NotePropertyName requeues -NotePropertyValue $requeues -Force
  $job | Add-Member -NotePropertyName last_result -NotePropertyValue ([pscustomobject]$res) -Force   # not a file: pending\ holds jobs only
  $job | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $q "pending\$($item.Name).tmp")
  Move-Item (Join-Path $q "pending\$($item.Name).tmp") (Join-Path $q "pending\$($item.Name)") -Force
  Remove-Item $item.FullName -Force
  Note "requeued: $($item.Name) ($why), not before $($notBefore.ToString('ddd HH:mm'))"
}
function Read-Job($path) { try { Get-Content $path -Raw | ConvertFrom-Json } catch { $null } }
function Ntfy-Maybe($t, $b) { if ($G) { Ntfy $t $b } }

Note "runner START pid $PID ($Name; queue $q; window $(if ($W) { "$($entry.window.open)-$($entry.window.close)" } else { 'none' }); guard $([bool]$G))"
foreach ($stale in Get-ChildItem (Join-Path $q 'running') -Filter *.json) {
  $j = Read-Job $stale.FullName
  if ($j -and $j.resumable) {
    Requeue $stale $j (Get-Date) ([int]$j.requeues) 'interrupted (resumable)' @{ job = $stale.Name; result = 'interrupted; requeued (resumable)'; noted = (Get-Date).ToString('o') }
  } else {
    Note "interrupted: $($stale.Name) (was running when the runner stopped)"
    Finish $stale 'failed' @{ job = $stale.Name; result = 'interrupted'; noted = (Get-Date).ToString('o') }
  }
}

while ($true) {
  $now = Get-Date
  $game = Poll-Guard
  if ($game) { Beat "paused: game ($game)"; Start-Sleep 5; continue }
  if ($G -and ($now - $lastGameSeen).TotalMinutes -lt $RESUME_AFTER_MIN) { Beat 'paused: game-free cooldown'; Start-Sleep 5; continue }
  if (-not (In-Window $now)) { Beat "paused: outside the run window (opens $((Next-Open $now).ToString('ddd HH:mm')))"; Start-Sleep 30; continue }
  $next = $null
  $cands = @(Get-ChildItem (Join-Path $q 'pending') -Filter *.json | Where-Object { $_.Extension -eq '.json' })
  # ordinal name order (Sort-Object is culture-aware: '0115_' vs '011_' sorted unexpectedly)
  $ordered = [System.Collections.Generic.List[object]]::new()
  foreach ($c in $cands) { $ordered.Add($c) }
  $ordered.Sort([Comparison[object]] { param($a, $b) [string]::CompareOrdinal($a.Name, $b.Name) })
  foreach ($c in $ordered) {
    $j = Read-Job $c.FullName
    $nb = [datetime]::MinValue
    if ($j -and $j.not_before -and [datetime]::TryParse("$($j.not_before)", [ref]$nb) -and $nb -gt $now) { continue }
    if ($j -and $W -and -not $j.resumable -and ($j.est_min -as [double])) {
      if ($now.AddMinutes([double]$j.est_min * $SAFETY) -gt (Window-Close $now)) { continue }   # waits for a fuller window
    }
    $next = $c; break
  }
  if (-not $next) { Beat "idle: $($cands.Count) pending, none startable"; Start-Sleep $(if ($cands.Count) { 15 } else { 30 }); continue }
  $dest = Join-Path $q "running\$($next.Name)"
  try { Move-Item $next.FullName $dest -ErrorAction Stop } catch { Start-Sleep 5; continue }
  $item = Get-Item $dest
  $start = Get-Date
  $job = Read-Job $item.FullName
  if (-not $job -or -not $job.cmd) {
    Note "refused: $($item.Name) has no cmd"
    Finish $item 'failed' @{ job = $item.Name; result = 'refused: no cmd' }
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
  $log = Join-Path $Logs "$($item.BaseName).log"
  foreach ($f in $log, "$log.err") {
    if (Test-Path $f) { Move-Item $f ($f -replace '\.log', ".$((Get-Item $f).LastWriteTime.ToString('yyyyMMdd-HHmmss')).log") -Force }
  }
  Note "run: $($item.Name): $($job.desc)"
  # Streaming: child Python flushes per line, and Start-Process hands the log files to the child
  # as its own stdout/stderr handles (no PowerShell buffering in between), so the log grows live.
  $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
  $p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $job.cmd -RedirectStandardOutput $log `
    -RedirectStandardError "$log.err" -NoNewWindow -PassThru
  $null = $p.Handle  # without this, ExitCode is $null after the process exits
  $close = Window-Close $start
  $low = 0; $oom = $null; $stop = $null
  while (-not $p.WaitForExit(5000)) {
    Beat "running: $($item.Name) since $($start.ToString('HH:mm'))"
    if ($MinFreeGB -gt 0) {
      $avail = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableBytes / 1GB
      if ($avail -lt $MinFreeGB) { $low++ } else { $low = 0 }
      if ($low -ge 3) { $oom = [math]::Round($avail, 2); $stop = 'memory'; Note "low memory: $($item.Name) stopped, $oom GB available (guard $MinFreeGB GB)" }
    }
    if (-not $stop -and (Get-Date) -ge $close) { $stop = 'window' }
    if (-not $stop) { $g = Poll-Guard; if ($g) { $stop = "game:$g" } }
    if ($stop) { Stop-Tree $p.Id; $p.WaitForExit(30000) | Out-Null; break }
  }
  $rc = $p.ExitCode
  $min = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
  $res = @{ job = $item.Name; desc = $job.desc; rc = $rc; minutes = $min; started = $start.ToString('o'); log = $log }
  if ($stop -like 'game:*') {
    $n = 1 + [int]$job.requeues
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
  $to = if ($rc -eq 0 -and $null -eq $oom) { 'done' } else { 'failed' }
  Note "$to`: $($item.Name) rc=$rc after $min min"
  if ($null -ne $oom) { $res.result = "stopped: low memory ($oom GB available)" }
  Finish $item $to $res
  if ($to -eq 'failed') { Ntfy-Maybe 'queue job FAILED' "$env:COMPUTERNAME`: $($item.Name) rc=$rc - moved to failed" }
}
