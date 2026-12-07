# Windows process ownership for the runner and its handover. PID alone is not identity.
function Get-WorkerProcesses {
  @(Get-CimInstance Win32_Process -ErrorAction Stop)
}

function Get-ProcessIdentity($process) {
  [pscustomobject]@{
    pid = [int]$process.ProcessId
    created = $process.CreationDate.ToUniversalTime().Ticks.ToString()
  }
}

function Find-ProcessIdentity($processes, $identity) {
  $processes | Where-Object {
    $_.ProcessId -eq $identity.pid -and
    $_.CreationDate.ToUniversalTime().Ticks.ToString() -eq $identity.created
  } | Select-Object -First 1
}

function Get-WorkerTree($processes, $roots) {
  # A child still reports its original ParentProcessId after its parent has exited. Check
  # creation order and avoid following a reused PID into a different process's children.
  $owned = @{}
  $live = @{}
  foreach ($process in $processes) { $live[[int]$process.ProcessId] = $process }
  foreach ($root in $roots) { $owned[[int]$root.pid] = $root }
  do {
    $before = $owned.Count
    foreach ($process in $processes) {
      if ($owned.ContainsKey([int]$process.ProcessId)) { continue }
      $parentId = [int]$process.ParentProcessId
      if (-not $owned.ContainsKey($parentId)) { continue }
      $parent = $owned[$parentId]
      $liveParent = $live[$parentId]
      if ($liveParent -and -not (Find-ProcessIdentity @($liveParent) $parent)) { continue }
      if ($process.CreationDate.ToUniversalTime().Ticks -lt [long]$parent.created) { continue }
      $owned[[int]$process.ProcessId] = Get-ProcessIdentity $process
    }
  } while ($owned.Count -ne $before)
  @($owned.Values)
}

function Stop-WorkerTree($roots) {
  $owned = @(Get-WorkerTree (Get-WorkerProcesses) $roots)
  # taskkill can miss a subtree when a parent has already exited. Snapshot first, then
  # terminate and verify every owned process against its creation time.
  foreach ($root in $roots) {
    if ($root.pid -eq $PID) { throw 'Refusing to stop the current process' }
    if (Find-ProcessIdentity (Get-WorkerProcesses) $root) {
      try { & taskkill.exe /T /F /PID $root.pid 2>&1 | Out-Null } catch { } # verify below
    }
  }
  foreach ($attempt in 1..5) {
    $processes = Get-WorkerProcesses
    $owned = @(Get-WorkerTree $processes $owned)
    $alive = @($owned | Where-Object { Find-ProcessIdentity $processes $_ })
    if (-not $alive.Count) { return }
    foreach ($process in $alive) {
      if ($process.pid -eq $PID) { throw 'Refusing to stop the current process' }
      # Checking StartTime on the Process object prevents a recycled PID from being killed.
      $target = Get-Process -Id $process.pid -ErrorAction SilentlyContinue
      if ($target -and (Find-ProcessIdentity (Get-WorkerProcesses) $process)) {
        Stop-Process -InputObject $target -Force -ErrorAction SilentlyContinue
      }
    }
    Start-Sleep -Milliseconds 200
  }
  $processes = Get-WorkerProcesses
  $alive = @($owned | Where-Object { Find-ProcessIdentity $processes $_ })
  if ($alive.Count) { throw "Process tree did not stop (PIDs $($alive.pid -join ', '))" }
}
