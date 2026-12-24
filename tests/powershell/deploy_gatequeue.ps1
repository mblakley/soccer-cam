# deploy_worker.ps1 -Mode GateQueue -DryRun with the remoting and task cmdlets replaced by functions
# (a function takes precedence over a cmdlet), so the plan and copies the deploy would send are
# recorded instead of sent. Scenarios:
#   remote-drive  the worker root is a bare drive this PC lacks ("Q:"): paths are built as strings
#                 and always get their separator ("Q:\runner", never the drive-relative "Q:runner")
#   local         the queue-check block runs for real on -LocalRoot: a first install's dry run must
#                 find (create) the new queue's empty dirs
#   redeploy      the queue's own task exists: the plan names it as plain text, although remoting
#                 returns the name with the computer it came from attached
#   no-killmatch  a legacy task without -KillMatch is refused before any queue dir is created
param([Parameter(Mandatory)] [string] $Deploy, [Parameter(Mandatory)] [string] $Scenario, [string] $LocalRoot)
$ErrorActionPreference = 'Stop'
# The CI parent is PowerShell 7. Load the child host's inbox modules by path so Get-FileHash and
# ConvertTo-SecureString exist in Windows PowerShell even when its inherited module lookup fails.
foreach ($module in 'Microsoft.PowerShell.Utility', 'Microsoft.PowerShell.Security') {
  Import-Module -Name (Join-Path $PSHOME "Modules\$module\$module.psd1") -Force -ErrorAction Stop
}

if ($Scenario -in 'remote-drive', 'redeploy') {
  $present = @((Get-PSDrive -PSProvider FileSystem).Name)
  $drive = @('Q', 'R', 'S', 'U', 'V', 'W', 'Y', 'Z' | Where-Object { $_ -notin $present })[0]
  if (-not $drive) { throw 'no absent drive letter for the fixture' }
  $root = "${drive}:"
} else {
  if (-not $LocalRoot) { throw "$Scenario needs -LocalRoot" }
  $root = $LocalRoot
}
$queue = "$root\queue"
$legacyPending = "$root\pending"
$fixtureConfig = @{
  root = $root
  queues = @(@{ name = 'test_gpu_runner'; queue = $queue; logs = "$root\logs"; min_free_gb = 1 })
  task = @{ user = 'training'; logon = 'Password' }
} | ConvertTo-Json -Depth 4

# Mocks run in the deploy script's scope ($script: would be its scope), so they record into a
# uniquely named object the deploy cannot shadow.
$fixtureRecord = @{
  calls = [Collections.ArrayList]::new(); copies = [Collections.ArrayList]::new(); local = $Scenario -notin 'remote-drive', 'redeploy'
  redeploy = $Scenario -eq 'redeploy'
}
function Import-Clixml {
  param([string] $LiteralPath)
  New-Object PSCredential('WORKER\training', (ConvertTo-SecureString 'fixture' -AsPlainText -Force))
}
function Test-WSMan { [CmdletBinding()] param([Parameter(Position = 0)] $ComputerName) $true }
function New-PSSession { param($ComputerName, $Credential) 'fixture-session' }
function Remove-PSSession { param([Parameter(Position = 0)] $Session) }
function Copy-Item { param($ToSession, $LiteralPath, $Destination) $null = $fixtureRecord.copies.Add($Destination) }
# The worker has no tasks yet; the test PC's own scheduled tasks must not matter.
function Get-ScheduledTask { [CmdletBinding()] param($TaskName) }
function Invoke-Command {
  param($Session, [scriptblock] $ScriptBlock, [object[]] $ArgumentList)
  $null = $fixtureRecord.calls.Add(@($ArgumentList))
  if ($fixtureRecord.calls.Count -eq 1) { return $fixtureConfig }   # worker.json
  # The queue check (call 2) runs here for a local root; the install and the handover wait never run.
  if ($fixtureRecord.local -and $fixtureRecord.calls.Count -eq 2) { return & $ScriptBlock @ArgumentList }
  if ($fixtureRecord.redeploy -and $fixtureRecord.calls.Count -eq 2) {
    return 'test_gpu_runner' | Add-Member -NotePropertyName PSComputerName -NotePropertyValue 'fixture-host' -PassThru
  }
}

$legacy = @{ OldTasks = 'legacy_queue'; BusyDir = $legacyPending; HoldDir = $legacyPending; BusyMatch = 'gpuq\\pending\\\d+[^\\]*\.ps1' }
if ($Scenario -eq 'no-killmatch') {
  $refused = $null
  try { & $Deploy -Mode GateQueue -Machine fixture-host -CredentialFile fixture.xml -Root $root -DryRun @legacy | Out-Null }
  catch { $refused = $_.Exception.Message }
  if ($refused -notmatch 'KillMatch is required') { throw "expected the -KillMatch refusal, got: $refused" }
  if (Test-Path -LiteralPath $queue) { throw 'a refused deploy created queue dirs' }
  if ($fixtureRecord.calls.Count -ne 2) { throw "refused deploy made $($fixtureRecord.calls.Count) remote calls" }
  'PASS deploy-no-killmatch'
  return
}

& $Deploy -Mode GateQueue -Machine fixture-host -CredentialFile fixture.xml -Root $root -DryRun @legacy `
  -KillMatch 'gpuq\\legacy\.py' | Out-Null
if ($LASTEXITCODE -ne 0) { throw "deploy exited $LASTEXITCODE" }

if ($fixtureRecord.calls.Count -ne 4) { throw "expected 4 remote calls, saw $($fixtureRecord.calls.Count)" }
if ($fixtureRecord.calls[0][0] -ne "$root\runner") { throw "worker.json read from $($fixtureRecord.calls[0][0])" }
$install = $fixtureRecord.calls[2]
$runner, $stage, $manifest, $plan = $install[0], $install[1], ($install[2] | ConvertFrom-Json), ($install[3] | ConvertFrom-Json)
if ($runner -ne "$root\runner") { throw "runner dir $runner" }
if (-not $stage.StartsWith("$root\runner\next-")) { throw "stage dir $stage" }
if ($fixtureRecord.calls[1][1] -ne $stage) { throw 'stage created in a different place than the install uses' }
foreach ($name in 'queue_runner.ps1', 'process_tree.ps1', 'handover.ps1') {
  if (-not @($manifest | Where-Object { $_.destination -eq "$root\runner\$name" }).Count) { throw "no install of $name" }
  if ("$stage\$name" -notin $fixtureRecord.copies) { throw "$name not staged in $stage" }
}
if ($Scenario -eq 'redeploy') {
  if ($install[3] -match 'PSComputerName') { throw "task names were not sent as text: $($install[3])" }
  if ((@($plan.OldTasks) -join '|') -ne 'legacy_queue|test_gpu_runner') { throw "OldTasks $($plan.OldTasks -join ', ')" }
  'PASS deploy-redeploy'
  return
}
if ((@($plan.BusyDir) -join '|') -ne "$queue\running|$legacyPending") { throw "BusyDir $($plan.BusyDir -join ', ')" }
if ((@($plan.HoldDir) -join '|') -ne "$queue\pending|$legacyPending") { throw "HoldDir $($plan.HoldDir -join ', ')" }
if ((@($plan.NewQueues) -join '|') -ne $queue -or (@($plan.OldTasks) -join '|') -ne 'legacy_queue' -or
    $plan.RunnerDir -ne $runner -or -not $plan.DryRun -or -not $plan.RequireIdle) { throw 'unexpected plan' }
if ($Scenario -eq 'local') {
  foreach ($name in 'pending', 'running', 'done', 'failed') {
    if (-not (Test-Path -LiteralPath "$queue\$name" -PathType Container)) { throw "dry run left no $queue\$name" }
  }
  if (-not (Test-Path -LiteralPath $stage -PathType Container)) { throw 'dry run did not create its staging dir' }
}
"PASS deploy-$Scenario"
