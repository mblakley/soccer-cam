# Does scoring a find on the frames around it tell the ball from what looks like it? (tubes.py; plan and rule in
# EXPERIMENTS.md)
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_tubes.ps1 -Work <private folder> `
#       -Server <address> -Run <trained model's folder> -Scores <its field_score files> `
#       -Practice "<folder under video>,<folder under video>" -Games "<folder under video>,<folder under video>"
#
# Three steps. The following is checked on the practice games; if it does not hold, the job stops (exit code 3).
# Three marks a game show how long the main run takes; above -MaxMinutes it stops (exit code 4), and the same
# command with a higher limit goes on from there. Then the main run. On the processor only, from a clean Git
# checkout, as a job of the worker's queue (training/docs/FLEET.md). Refuses to start while a model is training.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Run,
  [Parameter(Mandatory)][string]$Scores,
  [Parameter(Mandatory)][string]$Practice,
  [Parameter(Mandatory)][string]$Games,
  [int]$MaxMinutes = 60,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m, [int]$code = 2) { Say $m; exit $code }
function Start-Step([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}
function Report([string]$part) { Get-Content "$Work\$part\report.json" -Raw | ConvertFrom-Json }

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
$practiceDirs = @($Practice -split ',' | ForEach-Object { "\\$Server\video\$($_.Trim())" })
$gameDirs = @($Games -split ',' | ForEach-Object { "\\$Server\video\$($_.Trim())" })
foreach ($p in $practiceDirs + $gameDirs + @($Run, $Scores)) { if (-not (Test-Path $p)) { Stop-Run "refused: $p is not there" } }
New-Item -ItemType Directory -Force "$Work\stage" | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Start-Step @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_tubes.py')
$common = @('--run', $Run, '--stage', "$Work\stage", '--require-clean')
$tool = @('-m', 'training.experiments.hare.tubes')

if (-not (Test-Path "$Work\pairs\report.json")) {
  Start-Step ($tool + @('--pairs', '--game-dir') + $practiceDirs + $common + @('--out', "$Work\pairs"))
}
if (-not (Report 'pairs').follows) { Stop-Run 'STOP: the following does not hold often enough; the main run was not started' 3 }
$main = $tool + @('--game-dir') + $gameDirs + @('--scores', $Scores) + $common
if (-not (Test-Path "$Work\trial\report.json")) { Start-Step ($main + @('--trial', '--out', "$Work\trial")) }
$minutes = (Report 'trial').whole_run_minutes
if ($minutes -gt $MaxMinutes) { Stop-Run "STOP: the main run would take about $minutes minutes, more than $MaxMinutes" 4 }
if (-not (Test-Path "$Work\main\report.json")) { Start-Step ($main + @('--out', "$Work\main")) }
Say 'DONE: every find followed'
