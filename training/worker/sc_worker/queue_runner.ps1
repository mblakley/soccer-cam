# Runs a GPU worker's job queue, one job at a time, unattended.
#
# Queue: C:\sc-worker\queue\{pending,running,done,failed}. A job is a JSON file
# {"desc": "...", "cmd": "..."} dropped into pending (write NAME.json.tmp, then rename).
# Jobs run in name order. Each runs as `cmd /c <cmd>`, with its output in
# C:\sc-worker\logs\<job>.log; exit 0 moves the file to done, anything else to failed.
# Its result is a line in C:\sc-worker\queue\runner.log and a <job>.result.json beside it.
# A job left in running when the runner starts (a reboot or kill) moves to failed, marked
# "interrupted": it is never re-run blind. Each job pushes its own results to the server.
#
# Registered as the scheduled task sc_queue_runner (at startup, as the worker's user,
# whether or not anyone is logged on); a second copy exits at once (a named mutex).
$ErrorActionPreference = 'Continue'
$root = 'C:\sc-worker'
$q = Join-Path $root 'queue'
$logs = Join-Path $root 'logs'
foreach ($d in 'pending', 'running', 'done', 'failed') { New-Item -ItemType Directory -Force (Join-Path $q $d) | Out-Null }
New-Item -ItemType Directory -Force $logs | Out-Null
$rlog = Join-Path $q 'runner.log'
function Note([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Add-Content $rlog }

$mutex = New-Object System.Threading.Mutex($false, 'Global\sc_queue_runner')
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
  $p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $job.cmd -RedirectStandardOutput $log `
    -RedirectStandardError "$log.err" -NoNewWindow -PassThru
  $null = $p.Handle  # without this, ExitCode is $null after the process exits
  $p.WaitForExit()
  $rc = $p.ExitCode
  $to = if ($rc -eq 0) { 'done' } else { 'failed' }
  $min = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
  Note "$to`: $($item.Name) rc=$rc after $min min"
  Finish $item $to @{ job = $item.Name; desc = $job.desc; rc = $rc; minutes = $min; started = $start.ToString('o'); log = $log }
}
