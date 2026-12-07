# guardjob_run.ps1 - one general GPU job on FORTNITE-OP, dispatched by the Ph1GameGuard queue.
#
# The job is the same shape as a laptop queue job (sc_worker/queue_runner.ps1):
#   D:\opstage\gpuq\jobs\<name>.json  {"desc": "...", "cmd": "...", "resumable": true|false, "est_min": N}
# and runs as `cmd /c <cmd>` with stdout/stderr streamed to D:\opstage\gpuq\logs\<name>.log (+ .err)
# (PYTHONUNBUFFERED=1). The queue entry on the share names this wrapper and an exit_file:
#   {"desc": "...", "cmd": "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden
#     -File D:\opstage\gpuq\runner\guardjob_run.ps1 -Name <name>",
#    "exit_file": "D:\opstage\gpuq\status\<name>.exit"}
# The name carries "guardjob_", so the guard kills this wrapper and its whole process tree the
# moment a game takes the GPU and requeues the job (same cmd). Gaming always wins.
#
# Window (Mark 2026-12-06): Mon-Fri 07:00-14:30 only. Weekend runs are not offered here (the
# weekend allowance, one job of at most 60 min, stays with guardjob_bseg.ps1).
#   resumable job (it continues where it stopped when re-run with the identical cmd): runs until
#     14:30, then is killed and paused: exit 75 + the next window's opening, and the guard puts it
#     back in pending until then. Dispatched outside the window: paused the same way, nothing runs.
#   other jobs need est_min: started only if now + est_min x 1.3 ends by 14:30 (else paused to the
#     next window; refused if it can never fit); killed at 14:30 (exit 4).
# Also refused: D: under the 100 GB floor (+2), a bad name or job file. The wrapper stops its job
# and pauses (75) if the guard stops polling (guard.status older than 3 min): nothing runs unguarded.
# Exit: 0 done, 2 refused, 4 killed at the window end (not resumable), 75 paused (resume later),
# else the job's own exit code. The code (and for 75 the not-before time) goes to the exit_file;
# a summary to D:\opstage\gpuq\status\<name>.result.json, progress lines to <name>.status.
# -EndAt (tests and calibration) ends the window earlier than 14:30, never later; once past, it is ignored.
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
function Next-Open([datetime]$t) {
  # the next weekday 07:00 strictly after the current window (or today's, before 07:00)
  $d = $t.Date
  if ($t -ge $d.AddHours(7)) { $d = $d.AddDays(1) }
  while ($d.DayOfWeek -in 'Saturday', 'Sunday') { $d = $d.AddDays(1) }
  return $d.AddHours(7)
}
function Guard-Age {
  try { return ((Get-Date) - (Get-Item $GUARD_STATUS -ErrorAction Stop).LastWriteTime).TotalSeconds } catch { return 1e9 }
}

$jf = "$G\jobs\$Name.json"
try { $job = Get-Content $jf -Raw | ConvertFrom-Json } catch { $job = $null }
if (-not $job -or -not $job.cmd) { Quit 2 "no job file with a cmd at $jf" }
$resumable = [bool]$job.resumable
if (-not $resumable -and -not ($job.est_min -as [double])) { Quit 2 'a job that is not resumable needs est_min' }

$now = Get-Date
$open = $now.Date.AddHours(7); $windowEnd = $now.Date.AddHours(14).AddMinutes(30)
if ($now.DayOfWeek -in 'Saturday', 'Sunday' -or $now -lt $open -or $now -ge $windowEnd) {
  Quit $PAUSE 'outside the weekday window 07:00-14:30' (Next-Open $now)
}
$deadline = if ($EndAt -gt $now -and $EndAt -lt $windowEnd) { $EndAt } else { $windowEnd }  # a past -EndAt is spent
if (-not $resumable) {
  $est = [double]$job.est_min * $SAFETY
  if ($est -gt 450) { Quit 2 "est_min x $SAFETY = $([math]::Round($est)) min never fits the 07:00-14:30 window" }
  if ($now.AddMinutes($est) -gt $deadline) { Quit $PAUSE "estimate $([math]::Round($est)) min ends after 14:30" (Next-Open $now) }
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
