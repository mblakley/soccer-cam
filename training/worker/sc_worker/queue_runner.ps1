# Runs a GPU worker's job queue, one job at a time, unattended.
#
# Queue: C:\sc-worker\queue\{pending,running,done,failed}. A job is a JSON file
# {"desc": "...", "cmd": "..."} dropped into pending (write NAME.json.tmp, then rename).
# Jobs run in name order. Each runs as `cmd /c <cmd>`, with its output in
# C:\sc-worker\logs\<job>.log; exit 0 moves the file to done, anything else to failed.
# Its result is a line in C:\sc-worker\queue\runner.log and a <job>.result.json beside it.
# A job left in running when the runner starts (a reboot or kill) moves to failed, marked
# "interrupted": it is never re-run blind. Each job pushes its own results to the server.
# A job is stopped and failed if available memory stays under 1 GB for 15 s (jobs may run
# beside a Docker stack or a test suite).
# Logs stream: PYTHONUNBUFFERED=1 and PYTHONIOENCODING=utf-8 are set for every job, and a job's
# stdout/stderr are file handles passed to the child, so <job>.log grows while it runs.
#
# Registered as the scheduled task sc_queue_runner (at startup, as the worker's user,
# whether or not anyone is logged on); a second copy exits at once (a named mutex).
#
# The same script runs a second, independent queue for test-stack jobs (task sc_stack_runner):
#   -Name sc_stack_runner -Queue C:\sc-worker\ttt\queue -Logs C:\sc-worker\ttt\jobs -MinFreeGB 0
# Its jobs run beside GPU jobs. With -MinFreeGB 0 the memory guard is off: a stack job stops
# its own stack on low memory, and killing its process tree would leave Docker running.
param(
  [string]$Name = 'sc_queue_runner',
  [string]$Queue = 'C:\sc-worker\queue',
  [string]$Logs = 'C:\sc-worker\logs',
  [double]$MinFreeGB = 1.0
)
$ErrorActionPreference = 'Continue'
$q = $Queue
$logs = $Logs
foreach ($d in 'pending', 'running', 'done', 'failed') { New-Item -ItemType Directory -Force (Join-Path $q $d) | Out-Null }
New-Item -ItemType Directory -Force $logs | Out-Null
$rlog = Join-Path $q 'runner.log'
$minFreeGB = $MinFreeGB
function Note([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Add-Content $rlog }

$mutex = New-Object System.Threading.Mutex($false, "Global\$Name")
if (-not $mutex.WaitOne(0)) { exit 0 }

function Finish($item, [string]$to, [hashtable]$res) {
  $res | ConvertTo-Json | Set-Content (Join-Path $q "$to\$($item.BaseName).result.json")
  Move-Item $item.FullName (Join-Path $q "$to\$($item.Name)") -Force
}

Note "runner START pid $PID"
foreach ($stale in Get-ChildItem (Join-Path $q 'running') -Filter *.json) {
  Note "interrupted: $($stale.Name) (was running when the runner stopped)"
  Finish $stale 'failed' @{ job = $stale.Name; result = 'interrupted'; noted = (Get-Date).ToString('o') }
}

while ($true) {
  $next = Get-ChildItem (Join-Path $q 'pending') -Filter *.json | Sort-Object Name | Select-Object -First 1
  if (-not $next) { Start-Sleep 30; continue }
  $dest = Join-Path $q "running\$($next.Name)"
  try { Move-Item $next.FullName $dest -ErrorAction Stop } catch { Start-Sleep 5; continue }
  $item = Get-Item $dest
  $start = Get-Date
  try { $job = Get-Content $item.FullName -Raw | ConvertFrom-Json } catch { $job = $null }
  if (-not $job -or -not $job.cmd) {
    Note "refused: $($item.Name) has no cmd"
    Finish $item 'failed' @{ job = $item.Name; result = 'refused: no cmd' }
    continue
  }
  $log = Join-Path $logs "$($item.BaseName).log"
  Note "run: $($item.Name): $($job.desc)"
  # Streaming: child Python flushes per line, and Start-Process hands the log files to the child
  # as its own stdout/stderr handles (no PowerShell buffering in between), so the log grows live.
  $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
  $p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $job.cmd -RedirectStandardOutput $log `
    -RedirectStandardError "$log.err" -NoNewWindow -PassThru
  $null = $p.Handle  # without this, ExitCode is $null after the process exits
  # Memory guard: GPU jobs may run beside a Docker stack or a test suite, so a job is
  # stopped (its whole process tree) when available memory stays under $minFreeGB for
  # three checks in a row (15 s), before Windows starts paging everything out.
  $low = 0; $oom = $null
  while (-not $p.WaitForExit(5000)) {
    $avail = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableBytes / 1GB
    if ($avail -lt $minFreeGB) { $low++ } else { $low = 0 }
    if ($low -ge 3) {
      $oom = [math]::Round($avail, 2)
      Note "low memory: $($item.Name) stopped, $oom GB available (guard $minFreeGB GB)"
      & taskkill.exe /T /F /PID $p.Id | Out-Null
      $p.WaitForExit()
      break
    }
  }
  $rc = $p.ExitCode
  $to = if ($rc -eq 0 -and $null -eq $oom) { 'done' } else { 'failed' }
  $min = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
  Note "$to`: $($item.Name) rc=$rc after $min min"
  $res = @{ job = $item.Name; desc = $job.desc; rc = $rc; minutes = $min; started = $start.ToString('o'); log = $log }
  if ($null -ne $oom) { $res.result = "stopped: low memory ($oom GB available)" }
  Finish $item $to $res
}
