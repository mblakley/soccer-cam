# Switch at an idle gap. The deployment stages new files and any new task names; this script
# owns existing definitions and files only after the old queues have drained.
param(
  [Parameter(Mandatory)] [string] $RunnerDir,
  [string] $StageDir = (Join-Path $RunnerDir 'next'),
  [string[]] $OldTasks = @(), [string[]] $NewTasks = @(),
  [string[]] $BusyDir = @(), [string] $BusyMatch = '', [string] $KillMatch = '',
  [string[]] $HoldDir = @(), [string] $ReturnTo = '', [string[]] $NewQueues = @(),
  [int] $MaxHours = 12,
  [switch] $DryRun,
  [switch] $RequireIdle
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'process_tree.ps1')
$hlog = Join-Path $RunnerDir 'handover.log'
function Write-HandoverLog([string]$message) {
  $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $message"
  try { Add-Content -LiteralPath $hlog -Value $line -Encoding UTF8 }
  catch { [Console]::Error.WriteLine($line) }
}
function Jobs([string]$dir) {
  if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw "queue directory unavailable: $dir" }
  Get-ChildItem -LiteralPath $dir -File -ErrorAction Stop | Where-Object {
    ($_.Extension -eq '.json' -and $_.Name -notlike '*.result.json') -or
    $_.Name -match '^\d+[^\\/]*\.ps1$'
  }
}
function Matches-Process($process, [string]$pattern) {
  $pattern -and $process.ProcessId -ne $PID -and $process.CommandLine -match $pattern -and
    $process.CommandLine -notmatch 'handover\.ps1'
}
function Busy($processes) {
  foreach ($dir in $BusyDir) { if (@(Jobs $dir).Count) { return "job in $dir" } }
  $process = $processes | Where-Object { Matches-Process $_ $BusyMatch } | Select-Object -First 1
  if ($process) { return "job process $($process.ProcessId) ($($process.Name))" }
}
$held = @{}
$token = [Guid]::NewGuid().ToString('N')
function Hold($processes, [switch]$Inspect) {
  $active = @($processes | Where-Object { Matches-Process $_ $BusyMatch })
  foreach ($dir in $HoldDir | Select-Object -Unique) {
    foreach ($job in @(Jobs $dir)) {
      # The legacy dispatcher leaves its running .ps1 in pending until the job exits.
      if ($job.Extension -eq '.ps1' -and @($active | Where-Object {
        $_.CommandLine -match [regex]::Escape($job.Name)
      }).Count) { continue }
      if ($Inspect) {
        $target = if ($ReturnTo) { $ReturnTo } else { $dir }
        if ($job.Extension -ne '.json' -or $target -notin $newPending) {
          throw "queued job '$($job.FullName)' needs its original runner before handover"
        }
        continue
      }
      $hold = Join-Path (Split-Path -Parent $dir) "handover_hold\$token"
      New-Item -ItemType Directory -Force -Path $hold | Out-Null
      $destination = Join-Path $hold $job.Name
      try {
        Move-Item -LiteralPath $job.FullName -Destination $destination -ErrorAction Stop
      } catch [System.IO.FileNotFoundException] {
        # A runner may have taken the job. Check busy again before stopping it.
        if (Test-Path -LiteralPath $job.FullName) { throw }
        continue
      }
      $held[$destination] = $dir
      Write-HandoverLog "held $($job.Name) from $dir"
    }
  }
}
function Check-Release([switch]$New) {
  $targets = @{}
  foreach ($path in $held.Keys) {
    $source = $held[$path]
    $target = if ($New -and $ReturnTo) { $ReturnTo } else { $source }
    if ($New -and ([IO.Path]::GetExtension($path) -ne '.json' -or $target -notin $newPending)) {
      throw "queued job '$path' cannot be handed to the new JSON queue; drain its original queue first"
    }
    $file = Join-Path $target (Split-Path -Leaf $path)
    if ($targets.ContainsKey($file) -or (Test-Path -LiteralPath $file)) { throw "queue item collision at $file" }
    if (-not (Test-Path -LiteralPath $target -PathType Container)) { throw "queue directory unavailable: $target" }
    $targets[$file] = $path
  }
  $targets
}
function Release([switch]$New) {
  $targets = Check-Release -New:$New
  foreach ($destination in $targets.Keys) {
    $source = $targets[$destination]
    Move-Item -LiteralPath $source -Destination $destination
    $held.Remove($source)
    Write-HandoverLog "released $destination"
  }
}
function Runner-Processes($processes) {
  # The old runner may outlive the scheduler's cmd.exe or uv launcher. Identify the two
  # supported cases: the runner script in this installation, and an explicit legacy match.
  $scriptPath = [regex]::Escape((Join-Path $RunnerDir 'queue_runner.ps1'))
  foreach ($process in $processes) {
    if ((Matches-Process $process $scriptPath) -or (Matches-Process $process $KillMatch)) {
      Get-ProcessIdentity $process
    }
  }
  # The current runner action can be launched with a relative script path. Cross-check the
  # old log's PID against its creation time and command before treating it as owned.
  foreach ($queue in $NewQueues) {
    $path = Join-Path $queue 'runner.log'
    if (-not (Test-Path -LiteralPath $path)) { continue }
    $line = Get-Content -LiteralPath $path -Tail 100 -Encoding UTF8 |
      Where-Object { $_ -match 'runner START pid \d+' } | Select-Object -Last 1
    if ($line -notmatch '^(\S+ \S+) runner START pid (\d+)') { continue }
    $logged = [datetime]::ParseExact($Matches[1], 'yyyy-MM-dd HH:mm:ss', [Globalization.CultureInfo]::InvariantCulture)
    $runnerPid = [int]$Matches[2]
    $runner = $processes | Where-Object {
      $_.ProcessId -eq $runnerPid -and (Matches-Process $_ 'queue_runner\.ps1') -and
      $_.CreationDate -ge $logged.AddSeconds(-15) -and $_.CreationDate -le $logged.AddSeconds(1)
    } | Select-Object -First 1
    if ($runner) { Get-ProcessIdentity $runner }
  }
}
function Stop-Runners($tasks, $roots) {
  $owned = @(Get-WorkerTree (Get-WorkerProcesses) $roots)
  foreach ($task in $tasks) { Stop-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue }
  Stop-WorkerTree $owned
  $left = @(Runner-Processes (Get-WorkerProcesses))
  if ($left.Count) { throw "runner processes remain (PIDs $($left.pid -join ', '))" }
}
function Check-Ready([string]$queue, [string]$task, [datetime]$since) {
  $readyPath = Join-Path $queue 'runner.ready'
  $heartbeat = Join-Path $queue 'runner.status'
  if (-not (Test-Path -LiteralPath $readyPath) -or -not (Test-Path -LiteralPath $heartbeat)) { return $false }
  if ((Get-Item -LiteralPath $readyPath).LastWriteTimeUtc -lt $since -or
      (Get-Item -LiteralPath $heartbeat).LastWriteTimeUtc -lt $since -or
      (Get-Content -LiteralPath $heartbeat -Raw) -notmatch 'paused: handover') { return $false }
  $identities = @((Get-Content -LiteralPath $readyPath -Raw -Encoding UTF8 | ConvertFrom-Json))
  if ($identities.Count -ne 1) { return $false }
  $process = Find-ProcessIdentity (Get-WorkerProcesses) $identities[0]
  $path = [regex]::Escape((Join-Path $RunnerDir 'queue_runner.ps1'))
  ($process -and (Matches-Process $process $path) -and
      (Get-ScheduledTask -TaskName $task).State -eq 'Running')
}

function Runner-Arguments([string]$name, [string]$queue) {
  # The action deploy_worker.ps1 registers for a queue task.
  '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -Name "{1}" -Queue "{2}"' -f
    (Join-Path $RunnerDir 'queue_runner.ps1'), $name, $queue
}
$oldStates = @{}
$installed = @{}
$pause = @()
$newStarted = @()
$oldChanged = $false
$oldStopAttempted = $false
$oldStopVerified = $false
$oldOwned = @()
$confirmed = $false
$newPending = @($NewQueues | ForEach-Object { Join-Path $_ 'pending' })
$lock = $null
$result = 0
try {
  if (-not $NewTasks.Count -or $NewTasks.Count -ne $NewQueues.Count) { throw 'each new task needs one queue' }
  if (-not $DryRun) {
    $lock = [IO.File]::Open((Join-Path $RunnerDir 'handover.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
  }
  Write-HandoverLog "START $(if ($DryRun) { '[dry run]' }) old tasks [$($OldTasks -join ', ')] -> new tasks [$($NewTasks -join ', ')]"
  $manifest = @((Get-Content -LiteralPath (Join-Path $StageDir 'install.json') -Raw -Encoding UTF8 | ConvertFrom-Json))
  if (-not $manifest.Count -or @($manifest | Group-Object destination | Where-Object Count -gt 1).Count) { throw 'invalid install manifest' }
  foreach ($entry in $manifest) {
    if ((Get-FileHash -LiteralPath (Join-Path $StageDir $entry.source) -Algorithm SHA256).Hash -ne $entry.sha256) {
      throw "staged file hash mismatch: $($entry.source)"
    }
  }
  # A task kept under its own name must already run this runner for its queue. Changing the action
  # of a Password-logon task needs the account password, which this script never holds (Windows:
  # "The user name or password is incorrect"), so a different action is refused before any change.
  for ($i = 0; $i -lt $NewTasks.Count; $i++) {
    $name = $NewTasks[$i]
    if ($name -notin $OldTasks) { continue }
    $actions = @((Get-ScheduledTask -TaskName $name).Actions)
    $expected = Runner-Arguments $name $NewQueues[$i]
    if ($actions.Count -ne 1 -or "$($actions[0].Execute)" -ne 'powershell.exe' -or "$($actions[0].Arguments)" -ne $expected) {
      throw "task $name does not run $expected; redeploy it under a new task name"
    }
  }
  $deadline = (Get-Date).AddHours($MaxHours)
  $previous = ''
  while ($true) {
    try {
      $processes = Get-WorkerProcesses
      if ($DryRun) { foreach ($dir in $HoldDir) { $null = @(Jobs $dir) } } else { Hold $processes }
      $busy = Busy $processes
    } catch {
      $busy = $_.Exception.Message
    }
    if (-not $busy) { break }
    if ($busy -ne $previous) { Write-HandoverLog "waiting: $busy"; $previous = $busy }
    if ($RequireIdle -or (Get-Date) -gt $deadline) { throw "old runner still busy: $busy" }
    Start-Sleep 15
  }
  if ($DryRun) {
    Hold (Get-WorkerProcesses) -Inspect
    Write-HandoverLog 'DONE (dry run): queues readable and idle; no changes made'
    exit 0
  }
  $null = Check-Release -New
  foreach ($name in $OldTasks) {
    $task = Get-ScheduledTask -TaskName $name
    $oldStates[$name] = $task.State
    # Recovery evidence if Windows interrupts the handover process itself. Scheduler exports
    # contain the prior definition, including its action, without the account password.
    Export-ScheduledTask -TaskName $name | Set-Content -LiteralPath (Join-Path $StageDir "$name.old.xml") -Encoding UTF8
  }
  foreach ($queue in $NewQueues) {
    $file = Join-Path $queue 'handover.pause'
    New-Item -ItemType File -Path $file -ErrorAction Stop | Out-Null
    $pause += $file
  }
  $oldChanged = $true
  foreach ($name in $OldTasks) { Disable-ScheduledTask -TaskName $name | Out-Null }
  # Disabling a task prevents future task starts, not dispatch by an existing process.
  # Hold arrivals again and check for a raced job before stopping any runner processes.
  Hold (Get-WorkerProcesses)
  $processes = Get-WorkerProcesses
  if ($busy = Busy $processes) { throw "a job started during handover: $busy" }
  $null = Check-Release -New
  $roots = @(Runner-Processes $processes | Sort-Object -Property pid -Unique)
  $runningCount = @($oldStates.Values | Where-Object { $_ -eq 'Running' }).Count
  if ($roots.Count -lt $runningCount) { throw 'inspectable process identity required for every running old task' }
  $oldOwned = @(Get-WorkerTree $processes $roots)
  $oldStopAttempted = $true
  Stop-Runners $OldTasks $roots
  $oldStopVerified = $true
  Write-HandoverLog 'old runner processes stopped'
  if ($busy = Busy (Get-WorkerProcesses)) { throw "queue became busy before install: $busy" }
  Hold (Get-WorkerProcesses)
  $null = Check-Release -New

  $backup = Join-Path $StageDir 'prev'
  New-Item -ItemType Directory -Path $backup | Out-Null
  for ($i = 0; $i -lt $manifest.Count; $i++) {
    $entry = $manifest[$i]
    $destination = $entry.destination
    $original = $null
    if (Test-Path -LiteralPath $destination) {
      $original = Join-Path $backup "$i"
      Copy-Item -LiteralPath $destination -Destination $original
    }
    $installed[$destination] = $original
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
    $incoming = "$destination.$token.tmp"
    Copy-Item -LiteralPath (Join-Path $StageDir $entry.source) -Destination $incoming
    if ((Get-FileHash -LiteralPath $incoming -Algorithm SHA256).Hash -ne $entry.sha256) {
      Remove-Item -LiteralPath $incoming
      throw "staged copy changed: $($entry.source)"
    }
    Move-Item -LiteralPath $incoming -Destination $destination -Force
  }
  $since = [datetime]::UtcNow
  for ($i = 0; $i -lt $NewTasks.Count; $i++) {
    $name = $NewTasks[$i]
    $newStarted += $name
    Enable-ScheduledTask -TaskName $name | Out-Null
    Start-ScheduledTask -TaskName $name
  }
  $ready = $false
  foreach ($attempt in 1..30) {
    $ready = $true
    for ($i = 0; $i -lt $NewTasks.Count; $i++) {
      if (-not (Check-Ready $NewQueues[$i] $NewTasks[$i] $since)) { $ready = $false; break }
    }
    if ($ready) { break }
    Start-Sleep 2
  }
  if (-not $ready) { throw 'a new runner did not become ready within 60 s' }
  # No task is dispatching while paused. Check for any final arrival in the old queues
  # before committing. Operators must redirect producers before a queue path changes.
  Hold (Get-WorkerProcesses)
  $null = Check-Release -New
  $confirmed = $true
  Release -New
  Write-HandoverLog 'DONE'
} catch {
  $result = 1
  Write-HandoverLog "ERROR: $($_.Exception.Message) $($_.InvocationInfo.PositionMessage)"
  try {
    if ($confirmed) {
      Release -New
    } else {
      if ($newStarted.Count) {
        foreach ($name in $newStarted) { Disable-ScheduledTask -TaskName $name | Out-Null }
        Stop-Runners $newStarted @(Runner-Processes (Get-WorkerProcesses))
      }
      foreach ($destination in $installed.Keys) {
        if ($installed[$destination]) {
          Copy-Item -LiteralPath $installed[$destination] -Destination $destination -Force
        } elseif (Test-Path -LiteralPath $destination) {
          Remove-Item -LiteralPath $destination
        }
      }
      if ($oldChanged) {
        if ($oldStopAttempted) {
          # The stop check can find descendants after the first snapshot. Its failure is
          # conclusive even if a later scan cannot link a survivor to an exited parent.
          $canRestart = $oldStopVerified
          if ($canRestart) {
            $processes = Get-WorkerProcesses
            $survivors = @(Get-WorkerTree $processes $oldOwned | Where-Object { Find-ProcessIdentity $processes $_ })
            $canRestart = -not $survivors.Count -and -not @(Runner-Processes $processes).Count
          }
          if (-not $canRestart) {
            foreach ($name in $OldTasks) { Disable-ScheduledTask -TaskName $name | Out-Null }
            throw 'old dispatcher shutdown is unverified; keeping tasks disabled and jobs held'
          }
        }
        foreach ($name in $oldStates.Keys) {
          if ($oldStates[$name] -eq 'Disabled') { continue }
          Enable-ScheduledTask -TaskName $name | Out-Null
          if ((Get-ScheduledTask -TaskName $name).State -ne 'Running') { Start-ScheduledTask -TaskName $name }
        }
      }
      Release
      Write-HandoverLog 'rolled back; original tasks and pending jobs restored'
    }
  } catch {
    Write-HandoverLog "RECOVERY REQUIRED: $($_.Exception.Message); held jobs: $($held.Keys -join ', '); backup: $StageDir"
    # Keep new dispatch paused if recovery could not safely finish.
    $pause = @()
  }
} finally {
  foreach ($file in $pause) { Remove-Item -LiteralPath $file -ErrorAction Stop }
  if ($lock) { $lock.Dispose() }
}
exit $result
