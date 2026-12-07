# guardjob_run.ps1 - one general GPU job on the guarded overflow worker, dispatched by game_guard.ps1.
#
# The job is the same shape as a laptop queue job (sc_worker/queue_runner.ps1):
#   D:\opstage\gpuq\jobs\<name>.json  {"desc": "...", "cmd": "...", "resumable": true|false, "est_min": N}
# and runs as `cmd /c <cmd>` with stdout/stderr streamed to D:\opstage\gpuq\logs\<name>.log (+ .err)
# (PYTHONUNBUFFERED=1). The queue entry on the share names this wrapper and an exit_file:
#   {"desc": "...", "cmd": "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden
#     -File D:\opstage\gpuq\runner\guardjob_run.ps1 -Name <name>",
#    "exit_file": "D:\opstage\gpuq\status\<name>.exit"}
# The name carries "guardjob_", so the guard kills this wrapper and its whole process tree the
# moment a game takes the GPU and requeues the job (same cmd).
#
# Run window: read from the box-local file D:\opstage\gpuq\window.json (kept on the box, not in
# this repository): {"days": ["Monday", ...], "open": "HH:mm", "close": "HH:mm"}. No valid file:
# nothing runs (exit 2).
#   resumable job (it continues where it stopped when re-run with the identical cmd): runs until
#     the close time, then is killed and paused: exit 75 + the next opening, and the guard puts it
#     back in pending until then. Dispatched outside the window: paused the same way, nothing runs.
#   other jobs need est_min: started only if now + est_min x 1.3 ends by the close time (else paused
#     to the next opening; refused if it can never fit); killed at the close time (exit 4).
# Also refused: D: under the 100 GB floor (+2), a bad name or job file. The wrapper stops its job
# and pauses (75) if the guard stops polling (guard.status older than 3 min): nothing runs unguarded.
# Exit: 0 done, 2 refused, 4 killed at the window end (not resumable), 75 paused (resume later),
# else the job's own exit code (3 when that is 2, 4 or 75). The code (and for 75 the not-before
# time) goes to the exit_file; a summary to D:\opstage\gpuq\status\<name>.result.json, progress
# lines to <name>.status.
# -EndAt (tests and calibration) ends the window earlier, never later; once past, it is ignored.
param([Parameter(Mandatory)] [string] $Name, [datetime] $EndAt = [datetime]::MaxValue)
$ErrorActionPreference = 'Stop'
$G = 'D:\opstage\gpuq'
$GUARD_STATUS = 'D:\ph1\guard.status'
$GUARD_STALE_S = 180
$SAFETY = 1.3
$PAUSE = 75
if ("$Name" -notmatch '^[A-Za-z0-9_.-]+$' -or "$Name" -match '\.\.') { throw "job name '$Name' is not a plain file name" }
New-Item -ItemType Directory -Force "$G\status", "$G\logs" | Out-Null
$status = "$G\status\$Name.status"
$exitFile = "$G\status\$Name.exit"
Remove-Item $exitFile -Force -ErrorAction SilentlyContinue
$started = Get-Date
function St([string]$m) { "$([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss')) $m" | Add-Content $status }
function Quit([int]$code, [string]$why, $notBefore = $null, $rc = $null) {
  $line = "$code"
  if ($null -ne $notBefore) { $line += ' ' + $notBefore.ToString('s') }
  @{ job = $Name; exit = $code; why = $why; rc = $rc; started = $started.ToString('o')
     minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
     not_before = $(if ($null -ne $notBefore) { $notBefore.ToString('s') } else { $null }) } |
    ConvertTo-Json | Set-Content "$G\status\$Name.result.json"
  St "EXIT $line ($why)"
  Set-Content $exitFile $line
  exit $code
}
function Get-Window {
  # the run window from the box-local window.json; $null when it is missing or invalid
  try {
    $w = Get-Content "$G\window.json" -Raw -ErrorAction Stop | ConvertFrom-Json
    $o = [TimeSpan]::Parse("$($w.open)"); $c = [TimeSpan]::Parse("$($w.close)")
    $days = @($w.days | ForEach-Object { [DayOfWeek]"$_" })
    if (-not $days.Count -or $c -le $o) { return $null }
    return @{ days = $days; open = $o; close = $c }
  } catch { return $null }
}
function Next-Open([datetime]$t) {
  # the next opening strictly after the current window (or today's, before it opens)
  $d = $t.Date
  if ($t -ge $d.Add($W.open)) { $d = $d.AddDays(1) }
  foreach ($i in 1..8) { if ($W.days -contains $d.DayOfWeek) { break }; $d = $d.AddDays(1) }
  return $d.Add($W.open)
}
function Guard-Age {
  try { return ((Get-Date) - (Get-Item $GUARD_STATUS -ErrorAction Stop).LastWriteTime).TotalSeconds } catch { return 1e9 }
}

$jf = "$G\jobs\$Name.json"
try { $job = Get-Content $jf -Raw | ConvertFrom-Json } catch { $job = $null }
if (-not $job -or -not $job.cmd) { Quit 2 "no job file with a cmd at $jf" }
$resumable = [bool]$job.resumable
if (-not $resumable -and -not ($job.est_min -as [double])) { Quit 2 'a job that is not resumable needs est_min' }

$W = Get-Window
if (-not $W) { Quit 2 "no valid run window in $G\window.json" }
$now = Get-Date
$open = $now.Date.Add($W.open); $windowEnd = $now.Date.Add($W.close)
if ($W.days -notcontains $now.DayOfWeek -or $now -lt $open -or $now -ge $windowEnd) {
  Quit $PAUSE 'outside the run window' (Next-Open $now)
}
$deadline = if ($EndAt -gt $now -and $EndAt -lt $windowEnd) { $EndAt } else { $windowEnd }  # a past -EndAt is spent
if (-not $resumable) {
  $est = [double]$job.est_min * $SAFETY
  if ($est -gt ($W.close - $W.open).TotalMinutes) { Quit 2 "est_min x $SAFETY = $([math]::Round($est)) min never fits the run window" }
  if ($now.AddMinutes($est) -gt $deadline) { Quit $PAUSE "estimate $([math]::Round($est)) min ends after the window closes" (Next-Open $now) }
}
$dFree = (Get-PSDrive D).Free / 1GB
if ($dFree -lt 102) { Quit 2 "D: free $([math]::Round($dFree, 1)) GB (< 100 GB floor + 2)" }
if ((Guard-Age) -gt $GUARD_STALE_S) { Quit $PAUSE 'the guard is not polling (guard.status is stale)' $now.AddMinutes(10) }

$log = "$G\logs\$Name.log"
foreach ($f in $log, "$log.err") {
  # keep earlier attempts' logs (a resumed job is re-run with the same name)
  if (Test-Path $f) { Move-Item $f ($f -replace '\.log', ".$((Get-Item $f).LastWriteTime.ToString('yyyyMMdd-HHmmss')).log") -Force }
}
St "START $($job.desc) | resumable=$resumable deadline $($deadline.ToString('HH:mm')) | cmd: $($job.cmd)"
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
$p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $job.cmd -RedirectStandardOutput $log `
  -RedirectStandardError "$log.err" -NoNewWindow -PassThru
$null = $p.Handle  # without this, ExitCode is $null after the process exits
while (-not $p.WaitForExit(15000)) {
  $why = $null
  if ((Get-Date) -ge $deadline) { $why = "window end $($deadline.ToString('HH:mm'))" }
  elseif ((Guard-Age) -gt $GUARD_STALE_S) { $why = 'the guard stopped polling' }
  if ($why) {
    & taskkill.exe /PID $p.Id /T /F 2>&1 | Out-Null
    $p.WaitForExit(30000) | Out-Null
    if ($resumable -or $why -like 'the guard*') {
      $nb = if ($why -notlike 'window*') { (Get-Date).AddMinutes(10) }
        elseif ($deadline -lt $windowEnd) { Get-Date }  # an -EndAt test: resumable at once
        else { Next-Open (Get-Date) }
      Quit $PAUSE "stopped at $why; resumes" $nb
    }
    Quit 4 "killed at $why"
  }
}
$rc = $p.ExitCode
if ($null -eq $rc) { Quit 3 'the job exit code could not be read' }
if ($rc -eq 0) { Quit 0 'done' $null 0 }
# a job code that collides with the wrapper's own meanings is reported as 3
$code = if ($rc -in 2, 4, $PAUSE) { 3 } else { $rc }
Quit $code "the job exited $rc" $null $rc
