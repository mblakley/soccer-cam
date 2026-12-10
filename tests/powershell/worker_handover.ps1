# Local transaction simulation. Scheduler/process state is mocked; queue files and hashes are real.
param(
  [Parameter(Mandatory)] [string]$Root,
  [Parameter(Mandatory)] [string]$WorkerSource,
  [ValidateSet('same-name', 'same-name-new-action', 'legacy', 'surviving-child', 'late-grandchild', 'not-ready', 'late-job', 'legacy-pending', 'unreadable', 'dry-run')]
  [string]$Scenario
)
$ErrorActionPreference = 'Stop'
# The CI parent is PowerShell 7. Load the child host's inbox module by path so Get-FileHash
# is available in Windows PowerShell even when its inherited module lookup cannot find it.
$utility = Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Utility\Microsoft.PowerShell.Utility.psd1'
Import-Module -Name $utility -Force -ErrorAction Stop
$runner = Join-Path $Root 'runner'
$stage = Join-Path $Root 'stage'
$queue = Join-Path $Root 'queue with spaces'
$pending = Join-Path $queue 'pending'
$running = Join-Path $queue 'running'
New-Item -ItemType Directory -Force -Path $runner,$stage,$pending,$running | Out-Null
$oldRunnerFile = Join-Path $runner 'queue_runner.ps1'
$newRunnerFile = Join-Path $stage 'queue_runner.ps1'
Set-Content -LiteralPath $oldRunnerFile -Value 'old code'
Set-Content -LiteralPath $newRunnerFile -Value 'new code'
$manifest = @{ source='queue_runner.ps1'; destination=$oldRunnerFile; sha256=(Get-FileHash $newRunnerFile).Hash }
ConvertTo-Json -InputObject @($manifest) -Compress | Set-Content -LiteralPath (Join-Path $stage 'install.json') -Encoding UTF8
$job = Join-Path $pending '001_test.json'
Set-Content -LiteralPath $job -Value '{"desc":"test","cmd":"echo test"}' -Encoding UTF8
$origHash = (Get-FileHash $job).Hash
$legacyJob = Join-Path $pending '002_legacy.ps1'
if ($Scenario -eq 'legacy-pending') { [IO.File]::WriteAllText($legacyJob, "exit 0`r`n", [Text.Encoding]::ASCII); $legacyHash=(Get-FileHash $legacyJob).Hash }

$legacy = $Scenario -in 'legacy', 'legacy-pending', 'surviving-child', 'late-grandchild'
$lateGrandchild = $Scenario -eq 'late-grandchild'
$unverifiedStop = $lateGrandchild -or $Scenario -eq 'surviving-child'
$newName = 'sc_test_runner'
$oldName = if ($legacy) { 'legacy_test' } else { $newName }
$oldCommand = if ($legacy) { 'uv run python C:\test\legacy_queue.py' } else { "powershell.exe -File `"$oldRunnerFile`"" }
$oldPid = 900001
$childPid = 900002
$newPid = 900003
$grandchildPid = 900004
$survivorPid = if ($lateGrandchild) { $grandchildPid } else { $childPid }
function FakeAction([string]$Arguments) { [pscustomobject]@{ Execute='powershell.exe'; Arguments=$Arguments } }
# The action deploy_worker.ps1 registers; a same-name redeploy keeps it unchanged.
$runnerArgs = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -Name "{1}" -Queue "{2}"' -f $oldRunnerFile, $newName, $queue
$oldArgs = if ($legacy -or $Scenario -eq 'same-name-new-action') { 'old action' } else { $runnerArgs }
$global:workerHandover_tasks = @{}
$global:workerHandover_tasks[$oldName] = [pscustomobject]@{ State='Running'; Actions=@(FakeAction $oldArgs) }
if ($legacy) { $global:workerHandover_tasks[$newName] = [pscustomobject]@{ State='Disabled'; Actions=@(FakeAction $runnerArgs) } }
$global:workerHandover_processes = @{}
function FakeProcess([int]$Id, [string]$Command, [int]$Parent=0) {
  [pscustomobject]@{ ProcessId=$Id; CommandLine=$Command; CreationDate=(Get-Date); Name='test-process.exe'; ParentProcessId=$Parent }
}
$global:workerHandover_processes[$oldPid] = FakeProcess $oldPid $oldCommand
if ($legacy -and -not $lateGrandchild) { $global:workerHandover_processes[$childPid] = FakeProcess $childPid 'python.exe C:\test\legacy_queue.py' $oldPid }
$global:workerHandover_starts = 0
$global:workerHandover_stops = 0
$global:workerHandover_disabled = 0
$global:workerHandover_actionUpdates = 0
function Get-CimInstance {
  # Add both descendants in Stop-Runners' snapshot, after handover recorded the first tree.
  # The final grandchild does not match the dispatcher command line on its own.
  if ($lateGrandchild -and -not $global:workerHandover_processes.ContainsKey($grandchildPid) -and
      @((Get-PSCallStack) | Where-Object FunctionName -eq 'Stop-Runners').Count) {
    $global:workerHandover_processes[$childPid] = FakeProcess $childPid 'python.exe C:\test\legacy_queue.py' $oldPid
    $global:workerHandover_processes[$grandchildPid] = FakeProcess $grandchildPid 'python.exe C:\test\job_worker.py' $childPid
  }
  @($global:workerHandover_processes.Values)
}
function Get-Process([int]$Id) { $global:workerHandover_processes[$Id] }
function taskkill.exe {
  $processId = [int]$args[-1]
  if ($unverifiedStop -and $processId -eq $survivorPid) { return }
  $null = $global:workerHandover_processes.Remove($processId)
}
function Stop-Process($InputObject) {
  $processId = [int]$InputObject.ProcessId
  if ($unverifiedStop -and $processId -eq $survivorPid) { return }
  $null = $global:workerHandover_processes.Remove($processId)
}
function Start-Sleep { }
function Get-ScheduledTask([string]$TaskName) { $global:workerHandover_tasks[$TaskName] }
function Export-ScheduledTask([string]$TaskName) { '<Task />' }
function Disable-ScheduledTask([string]$TaskName) {
  $global:workerHandover_disabled++
  $global:workerHandover_tasks[$TaskName].State = 'Disabled'
  if ($Scenario -eq 'late-job') { Set-Content -LiteralPath (Join-Path $running '009_late.ps1') -Value 'exit 0' }
}
function Enable-ScheduledTask([string]$TaskName) {
  $global:workerHandover_tasks[$TaskName].State = if ($global:workerHandover_processes.ContainsKey($oldPid) -and $TaskName -eq $oldName) { 'Running' } else { 'Ready' }
}
function Stop-ScheduledTask([string]$TaskName) {
  $global:workerHandover_stops++
  $global:workerHandover_tasks[$TaskName].State = 'Ready'
  # Match the scheduler behavior under test: stopping the task does not kill its process tree.
}
function New-ScheduledTaskAction([string]$Execute, [string]$Argument) { FakeAction $Argument }
function Set-ScheduledTask([string]$TaskName, $Action) {
  # Windows refuses an action change on a Password-logon task without the password.
  $global:workerHandover_actionUpdates++
  throw 'The user name or password is incorrect.'
}
function Start-ScheduledTask([string]$TaskName) {
  $global:workerHandover_starts++
  $global:workerHandover_tasks[$TaskName].State = 'Running'
  if ($TaskName -eq $newName -and (Get-Content -LiteralPath $oldRunnerFile) -eq 'new code') {
    if ($global:workerHandover_processes.ContainsKey($oldPid) -or $global:workerHandover_processes.ContainsKey($childPid)) { throw 'new task started with old processes alive' }
    $global:workerHandover_processes[$newPid] = FakeProcess $newPid "powershell.exe -File `"$oldRunnerFile`""
    if ($Scenario -ne 'not-ready') {
      $identity = @{ pid=$newPid; created=$global:workerHandover_processes[$newPid].CreationDate.ToUniversalTime().Ticks.ToString() }
      ConvertTo-Json -InputObject @($identity) | Set-Content -LiteralPath (Join-Path $queue 'runner.ready') -Encoding UTF8
      Set-Content -LiteralPath (Join-Path $queue 'runner.status') -Value 'paused: handover'
    }
  } else {
    $global:workerHandover_processes[$oldPid] = FakeProcess $oldPid $oldCommand
  }
}

$busyDir = if ($Scenario -eq 'unreadable') { Join-Path $Root 'unavailable' } else { $running }
$killMatch = if ($legacy) { 'legacy_queue\.py' } else { '' }
& (Join-Path $WorkerSource 'handover.ps1') -RunnerDir $runner -StageDir $stage -OldTasks @($oldName) -NewTasks @($newName) `
  -BusyDir @($busyDir) -HoldDir @($pending) -NewQueues @($queue) -KillMatch $killMatch -RequireIdle -DryRun:($Scenario -eq 'dry-run')
$handoverResult = $LASTEXITCODE
if ($unverifiedStop) {
  $heldJob = @(Get-ChildItem -LiteralPath (Join-Path $queue 'handover_hold') -Recurse -Filter '001_test.json')
  if ($handoverResult -eq 0 -or $global:workerHandover_starts -ne 0 -or
      $global:workerHandover_tasks[$oldName].State -ne 'Disabled' -or
      $global:workerHandover_processes.ContainsKey($oldPid) -or
      -not $global:workerHandover_processes.ContainsKey($survivorPid) -or
      ($lateGrandchild -and $global:workerHandover_processes.ContainsKey($childPid)) -or
      (Test-Path -LiteralPath $job) -or $heldJob.Count -ne 1 -or (Get-FileHash $heldJob[0].FullName).Hash -ne $origHash -or
      -not (Test-Path -LiteralPath (Join-Path $queue 'handover.pause'))) {
    throw 'rollback exposed held work or started another dispatcher while an old child survived'
  }
  Write-Output "PASS $Scenario"
  exit 0
}
if (-not (Test-Path -LiteralPath $job) -or (Get-FileHash $job).Hash -ne $origHash) { throw 'job did not return byte-for-byte' }
if (Test-Path -LiteralPath (Join-Path $queue 'handover.pause')) { throw 'queue left paused' }
switch ($Scenario) {
  { $_ -in 'same-name', 'legacy' } {
    if ($handoverResult -ne 0 -or $global:workerHandover_stops -ne 1 -or $global:workerHandover_starts -ne 1 -or
        $global:workerHandover_actionUpdates -or
        (Get-Content $oldRunnerFile) -ne 'new code' -or -not $global:workerHandover_processes.ContainsKey($newPid)) {
      throw 'successful switch did not start exactly one new task'
    }
  }
  'same-name-new-action' {
    if ($handoverResult -eq 0 -or $global:workerHandover_disabled -or $global:workerHandover_stops -or
        $global:workerHandover_starts -or $global:workerHandover_actionUpdates -or
        (Get-Content $oldRunnerFile) -ne 'old code' -or -not $global:workerHandover_processes.ContainsKey($oldPid) -or
        $global:workerHandover_tasks[$oldName].State -ne 'Running' -or
        -not (Select-String -LiteralPath (Join-Path $runner 'handover.log') -SimpleMatch 'redeploy it under a new task name' -Quiet)) {
      throw 'an action change on an existing task was not refused before any change'
    }
  }
  'not-ready' {
    if ($handoverResult -eq 0 -or (Get-Content $oldRunnerFile) -ne 'old code' -or
        $global:workerHandover_tasks[$oldName].Actions[0].Arguments -ne $runnerArgs -or $global:workerHandover_starts -ne 2 -or
        -not $global:workerHandover_processes.ContainsKey($oldPid) -or $global:workerHandover_processes.ContainsKey($newPid)) {
      throw 'timeout did not roll back the executable, action, processes and jobs'
    }
  }
  'late-job' {
    if ($handoverResult -eq 0 -or $global:workerHandover_stops -ne 0 -or $global:workerHandover_starts -ne 0 -or
        -not (Test-Path -LiteralPath (Join-Path $running '009_late.ps1'))) { throw 'raced job was not protected' }
  }
  'legacy-pending' {
    if ($handoverResult -eq 0 -or $global:workerHandover_stops -ne 0 -or (Get-FileHash $legacyJob).Hash -ne $legacyHash) {
      throw 'legacy job was not returned in its original bytes'
    }
  }
  'unreadable' {
    if ($handoverResult -eq 0 -or $global:workerHandover_disabled -or $global:workerHandover_stops -or $global:workerHandover_starts) {
      throw 'missing directory did not block cutover'
    }
  }
  'dry-run' {
    if ($handoverResult -ne 0 -or $global:workerHandover_disabled -or $global:workerHandover_stops -or $global:workerHandover_starts -or $global:workerHandover_actionUpdates -or
        (Get-Content $oldRunnerFile) -ne 'old code') { throw 'dry run modified task or runner state' }
  }
}
Write-Output "PASS $Scenario"
exit 0
