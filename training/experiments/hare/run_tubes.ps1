# Does following a find for a few frames tell the ball from what looks like it? (tubes.py; plan and rule in
# EXPERIMENTS.md)
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_tubes.ps1 -Work <private folder> `
#       -Server <address> -Practice "<folder under video>,<folder under video>" -Pairs "<run>=<scores>,<run>=<scores>"
#
# Each pair is the folder of a trained model and that of its field_score files. A trial of three marks a game
# runs first. On the processor only, from a clean Git checkout, as a job of the worker's queue
# (training/docs/FLEET.md). Refuses to start while a model is training. Safe to run again.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Practice,
  [Parameter(Mandatory)][string]$Pairs,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Run([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
$games = @($Practice -split ',' | ForEach-Object { "\\$Server\video\$($_.Trim())" })
$runs = @($Pairs -split ',' | ForEach-Object { ($_ -split '=')[0] })
$scores = @($Pairs -split ',' | ForEach-Object { ($_ -split '=')[1] })
foreach ($p in $games + $runs + $scores) { if (-not (Test-Path $p)) { Stop-Run "refused: $p is not there" } }
New-Item -ItemType Directory -Force "$Work\stage" | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_tubes.py')
foreach ($part in 'trial', 'tubes') {
  if (Test-Path "$Work\$part.json") { Say "kept: $Work\$part.json"; continue }
  $a = @('-m', 'training.experiments.hare.tubes', '--game-dir') + $games + @('--run') + $runs + @('--scores') + $scores
  $a += @('--stage', "$Work\stage", '--out', "$Work\$part.json", '--require-clean')
  if ($part -eq 'trial') { $a += @('--first', '3') }
  Run $a
}
Say 'DONE: every find followed'
