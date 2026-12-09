# deploy_worker.ps1 -Mode GateQueue against a worker whose root is on a drive this PC lacks.
# The remoting cmdlets are replaced by functions (a function takes precedence over a cmdlet), so
# the plan and the copy destinations the deploy would send are recorded instead of sent.
param([Parameter(Mandatory)] [string] $Deploy)
$ErrorActionPreference = 'Stop'

$present = @((Get-PSDrive -PSProvider FileSystem).Name)
$drive = @('Q', 'R', 'S', 'U', 'V', 'W', 'Y', 'Z' | Where-Object { $_ -notin $present })[0]
if (-not $drive) { throw 'no absent drive letter for the fixture' }
$root = "${drive}:\worker root\gpuq"
$queue = "$root\queue"
$legacyPending = "$root\pending"
$fixtureConfig = @{
  root = $root
  queues = @(@{ name = 'test_gpu_runner'; queue = $queue; logs = "$root\logs"; min_free_gb = 1 })
  task = @{ user = 'training'; logon = 'Password' }
} | ConvertTo-Json -Depth 4

# Mocks run in the deploy script's scope ($script: would be its scope), so they record into a
# uniquely named object the deploy cannot shadow.
$fixtureRecord = @{ calls = [Collections.ArrayList]::new(); copies = [Collections.ArrayList]::new() }
function Import-Clixml {
  param([string] $LiteralPath)
  New-Object PSCredential('WORKER\training', (ConvertTo-SecureString 'fixture' -AsPlainText -Force))
}
function Test-WSMan { [CmdletBinding()] param([Parameter(Position = 0)] $ComputerName) $true }
function New-PSSession { param($ComputerName, $Credential) 'fixture-session' }
function Remove-PSSession { param([Parameter(Position = 0)] $Session) }
function Copy-Item { param($ToSession, $LiteralPath, $Destination) $null = $fixtureRecord.copies.Add($Destination) }
function Invoke-Command {
  param($Session, [scriptblock] $ScriptBlock, [object[]] $ArgumentList)
  $null = $fixtureRecord.calls.Add(@($ArgumentList))
  if ($fixtureRecord.calls.Count -eq 1) { return $fixtureConfig }   # worker.json
  # later calls: existing task names (none), the install, the handover wait
}

& $Deploy -Mode GateQueue -Machine fixture-host -CredentialFile fixture.xml -Root $root -DryRun `
  -OldTasks legacy_queue -KillMatch 'gpuq\\legacy\.py' -BusyDir $legacyPending -HoldDir $legacyPending `
  -BusyMatch 'gpuq\\pending\\\d+[^\\]*\.ps1' | Out-Null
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
if ((@($plan.BusyDir) -join '|') -ne "$queue\running|$legacyPending") { throw "BusyDir $($plan.BusyDir -join ', ')" }
if ((@($plan.HoldDir) -join '|') -ne "$queue\pending|$legacyPending") { throw "HoldDir $($plan.HoldDir -join ', ')" }
if ((@($plan.NewQueues) -join '|') -ne $queue -or (@($plan.OldTasks) -join '|') -ne 'legacy_queue' -or
    $plan.RunnerDir -ne $runner -or -not $plan.DryRun -or -not $plan.RequireIdle) { throw 'unexpected plan' }
'PASS deploy-remote-drive'
