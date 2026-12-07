# deploy_fop.ps1 - deploy the overflow worker's game guard and job wrappers from a checkout, sha256-checked,
# then restart the guard and check it polls. Run from the operator's PC (Windows PowerShell 5.1):
#   powershell -NoProfile -File training\worker\fop\deploy_fop.ps1 -Src <checkout of main> -Machine <host> -Queue <queue share> -CredentialFile <cred.xml>
# Refuses unless the box is awake (never wakes it), the queue's running\ is empty and no guardjob
# process exists. Keeps each replaced file as <file>.bak_<yyyyMMdd-HHmm>.
#   D:\ph1\game_guard.ps1                     <- fop\game_guard.ps1 (task Ph1GameGuard)
#   D:\opstage\bif\guardjob_bseg.ps1, bseg_run.py
#   D:\opstage\gpuq\runner\guardjob_run.ps1    <- fop\guardjob_run.ps1 (general jobs)
#   D:\opstage\gpuq\runner\b008c_4070.ps1      <- sc_worker\b008c_4070.ps1 (run with -Root D:\opstage\gpuq -NoPowerMode)
param(
  [Parameter(Mandatory)] [string] $Src,
  [Parameter(Mandatory)] [string] $CredentialFile,
  [Parameter(Mandatory)] [string] $Machine,
  [Parameter(Mandatory)] [string] $Queue   # the guard's queue root (the share game_guard.ps1 names)
)
$ErrorActionPreference = 'Stop'
$files = @(
  @{ src = "$Src\training\worker\fop\game_guard.ps1"; dst = 'D:\ph1\game_guard.ps1' },
  @{ src = "$Src\training\worker\fop\guardjob_bseg.ps1"; dst = 'D:\opstage\bif\guardjob_bseg.ps1' },
  @{ src = "$Src\training\worker\fop\bseg_run.py"; dst = 'D:\opstage\bif\bseg_run.py' },
  @{ src = "$Src\training\worker\fop\guardjob_run.ps1"; dst = 'D:\opstage\gpuq\runner\guardjob_run.ps1' },
  @{ src = "$Src\training\worker\sc_worker\b008c_4070.ps1"; dst = 'D:\opstage\gpuq\runner\b008c_4070.ps1' }
)
foreach ($f in $files) {
  if (-not (Test-Path $f.src)) { throw "missing $($f.src)" }
  $t = $null; $e = $null
  if ($f.src -like '*.ps1') {
    $null = [System.Management.Automation.Language.Parser]::ParseFile($f.src, [ref]$t, [ref]$e)
    if ($e.Count) { throw "$($f.src) does not parse: $($e[0])" }
  }
}
if (-not (Test-WSMan $Machine -ErrorAction SilentlyContinue)) { throw "$Machine is not reachable (asleep?): never wake it; try later" }
$running = @(Get-ChildItem "$Queue\running" -ErrorAction Stop)
if ($running.Count) { throw "queue has a running job: $($running.Name -join ', ')" }
$s = New-PSSession -ComputerName $Machine -Credential (Import-Clixml $CredentialFile)
try {
  $stamp = Get-Date -Format 'yyyyMMdd-HHmm'
  $dsts = [string[]]@($files | ForEach-Object { $_.dst })
  Invoke-Command -Session $s -ArgumentList $dsts, $stamp -ScriptBlock {
    param($dsts, $stamp)
    $ErrorActionPreference = 'Stop'
    if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'guardjob_' }) { throw 'a guardjob is running' }
    if (-not (Test-Path D:\ph1\ntfy_topic.txt)) { throw 'D:\ph1\ntfy_topic.txt is missing (the guard reads its alert topic there)' }
    New-Item -ItemType Directory -Force D:\opstage\gpuq\runner, D:\opstage\gpuq\jobs, D:\opstage\gpuq\status, D:\opstage\gpuq\logs | Out-Null
    foreach ($d in $dsts) { if (Test-Path $d) { Copy-Item $d "$d.bak_$stamp" -Force } }
  }
  foreach ($f in $files) {
    $want = (Get-FileHash $f.src -Algorithm SHA256).Hash
    Copy-Item -ToSession $s -Path $f.src -Destination "$($f.dst).new" -Force
    $got = Invoke-Command -Session $s -ArgumentList $f.dst -ScriptBlock { param($p) (Get-FileHash "$p.new" -Algorithm SHA256).Hash }
    if ($got -ne $want) { throw "$($f.dst): copy $got != $want" }
    Invoke-Command -Session $s -ArgumentList $f.dst -ScriptBlock { param($p) Move-Item "$p.new" $p -Force }
    "$($f.dst) $($want.Substring(0, 12).ToLower())"
  }
  $since = Invoke-Command -Session $s -ScriptBlock {
    $since = Get-Date
    Stop-ScheduledTask -TaskName Ph1GameGuard
    Start-Sleep 3
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*D:\ph1\game_guard.ps1*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Start-ScheduledTask -TaskName Ph1GameGuard
    $since
  }
  # started, and then polling (a guard that logs its start but no poll line is hung: 2026-12-07)
  $lines = @()
  foreach ($i in 1..20) {
    Start-Sleep 5
    $lines = @(Invoke-Command -Session $s -ArgumentList $since -ScriptBlock {
        param($Since)
        Get-Content D:\ph1\guard.log -Tail 30 | Where-Object { $_ -match '^(\S+ \S+) ' -and [datetime]$Matches[1] -ge $Since.AddSeconds(-1) }
      })
    if ($lines.Count -ge 3) { break }
  }
  $lines | ForEach-Object { "guard: $_" }
  if (-not ($lines -match 'guard\+dispatcher started')) { throw 'the guard did not log a start within 100 s' }
  if ($lines.Count -lt 3) { throw 'the guard started but is not polling (fewer than 2 poll lines in 100 s): investigate before any job' }
  'Ph1GameGuard: ' + (Invoke-Command -Session $s { (Get-ScheduledTask -TaskName Ph1GameGuard).State.ToString() })
} finally { Remove-PSSession $s }
