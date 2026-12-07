# handover.ps1 - switch a GPU worker to a newly deployed runner at its next gap, without ever
# interrupting a running job. Started by deploy_worker.ps1 -WhenIdle as a one-shot scheduled task.
#
# Until the old runner is idle it keeps moving new jobs out of the old queue's pending dir(s) into
# <dir>\..\handover_hold (so the old runner starts nothing new). "Busy" = a file in any -BusyDir, or
# a process whose command line matches -BusyMatch. When idle: stops and disables -OldTasks, copies
# <runner dir>\next\* over the runner (each file checked against next\SHA256SUMS), enables and
# starts -NewTasks, checks each new runner logged a START, and puts the held jobs into -ReturnTo
# (default: back where they came from). -DryRun does all the waiting and logging but changes no task
# or file and returns the held jobs at once. Log: <runner dir>\handover.log.
param(
  [Parameter(Mandatory)] [string] $RunnerDir,
  [string[]] $OldTasks = @(), [string[]] $NewTasks = @(),
  [string[]] $BusyDir = @(), [string] $BusyMatch = '',
  [string[]] $HoldDir = @(), [string] $ReturnTo = '',
  [string[]] $NewQueues = @(),     # queue dirs whose runner.log must show a fresh START
  [int] $MaxHours = 12,
  [switch] $DryRun
)
$ErrorActionPreference = 'Stop'
$hlog = Join-Path $RunnerDir 'handover.log'
function H([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $(if ($DryRun) { '[dry run] ' })$m" | Add-Content $hlog }
$held = @{}   # held file -> original dir
function Hold {
  foreach ($d in $HoldDir) {
    $hd = Join-Path (Split-Path $d) 'handover_hold'
    New-Item -ItemType Directory -Force $hd | Out-Null
    foreach ($f in @(Get-ChildItem $d -Filter *.json -ErrorAction SilentlyContinue | Where-Object Extension -eq '.json')) {
      Move-Item $f.FullName (Join-Path $hd $f.Name) -Force
      $held[(Join-Path $hd $f.Name)] = $d
      H "held $($f.Name) from $d"
    }
  }
}
function Release {
  foreach ($k in @($held.Keys)) {
    $to = if ($ReturnTo) { $ReturnTo } else { $held[$k] }
    if (Test-Path $k) { Move-Item $k (Join-Path $to (Split-Path $k -Leaf)) -Force; H "returned $(Split-Path $k -Leaf) to $to" }
    $held.Remove($k)
  }
}
function Busy {
  foreach ($d in $BusyDir) { if (@(Get-ChildItem $d -Filter *.json -ErrorAction SilentlyContinue).Count) { return "job in $d" } }
  if ($BusyMatch) {
    $p = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match $BusyMatch -and $_.CommandLine -notmatch 'handover\.ps1' })
    if ($p.Count) { return "process $($p[0].ProcessId) $($p[0].Name)" }
  }
  return $null
}

H "START old tasks [$($OldTasks -join ', ')] -> new tasks [$($NewTasks -join ', ')]; busy dirs [$($BusyDir -join ', ')] match '$BusyMatch'; hold [$($HoldDir -join ', ')]"
$deadline = (Get-Date).AddHours($MaxHours)
$why = 'start'
try {
  while ($true) {
    Hold
    $b = Busy
    if (-not $b) { break }
    if ($b -ne $why) { H "waiting: $b"; $why = $b }
    if ((Get-Date) -gt $deadline) { H "GAVE UP after $MaxHours h (still busy: $b); old runner left in place"; Release; exit 3 }
    if ($DryRun -and $held.Count) { Release }
    Start-Sleep 15
  }
  H 'old runner idle'
  if ($DryRun) { H 'would stop/disable the old tasks, copy next\*, enable/start the new tasks'; Release; H 'DONE (dry run)'; exit 0 }
  foreach ($t in $OldTasks) {
    if (Get-ScheduledTask -TaskName $t -ErrorAction SilentlyContinue) {
      Stop-ScheduledTask -TaskName $t -ErrorAction SilentlyContinue
      Disable-ScheduledTask -TaskName $t | Out-Null
      H "stopped and disabled $t"
    }
  }
  # no process of the old runner may be left (a task's process can outlive Stop-ScheduledTask)
  if ($b = Busy) { H "ABORT: busy again after stopping the old tasks ($b): re-enable them by hand"; Release; exit 4 }
  $next = Join-Path $RunnerDir 'next'
  $sums = @(Get-Content (Join-Path $next 'SHA256SUMS'))
  foreach ($line in $sums) {
    $want, $f = $line -split '\s+', 2
    $src = Join-Path $next $f
    if ((Get-FileHash $src -Algorithm SHA256).Hash -ne $want) { throw "next\$f does not match SHA256SUMS" }
    Copy-Item $src (Join-Path $RunnerDir $f) -Force
    if ((Get-FileHash (Join-Path $RunnerDir $f) -Algorithm SHA256).Hash -ne $want) { throw "$f changed in the copy" }
    H "installed $f $($want.Substring(0, 12))"
  }
  $since = Get-Date
  foreach ($t in $NewTasks) { Enable-ScheduledTask -TaskName $t | Out-Null; Start-ScheduledTask -TaskName $t; H "enabled and started $t" }
  foreach ($nq in $NewQueues) {
    $ok = $false
    foreach ($i in 1..20) {
      Start-Sleep 3
      if (Get-Content (Join-Path $nq 'runner.log') -ErrorAction SilentlyContinue | Where-Object { $_ -match '^(\S+ \S+) runner START' -and [datetime]$Matches[1] -ge $since.AddSeconds(-1) }) { $ok = $true; break }
    }
    if (-not $ok) { H "ABORT: no runner START in $nq within 60 s; held jobs stay in handover_hold"; exit 5 }
    H "new runner started on $nq"
  }
  Release
  H 'DONE'
} catch {
  H "ERROR: $($_.Exception.Message)"
  exit 1
}
