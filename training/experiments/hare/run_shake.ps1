# Is today's measurement of camera shake sound, and does a quicker one give the same? On the processor, no models.
# (rules in shake_check.py and EXPERIMENTS.md, "Half size and the middle quarter also show more shake")
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_shake.ps1 -Work <private folder> -Server <host>
#
# First 600 frames from the middle clip of five training games, copied to this machine one at a time. Writes
# <Work>\check.json, then <Work>\cost.json for today's way (1), the same without the double work (1r), the middle
# quarter faded (1fs4) and following points (k). Runs from a clean Git checkout as a job of the worker's queue
# (training/docs/FLEET.md). Safe to run again: finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [string[]]$Games = @('2026.05.30 - vs Fairport (away)', '2026.06.01 - vs Pittsford Mustangs (away)', '2026.06.07 - vs Lakefront SC (home)',
                       '2026.06.04 - vs Irondequoit (away)', '2026.05.30 - vs Western NY Flash (away)'),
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
$folders = @($Games | ForEach-Object { "\\$Server\video\Heat_2012s\$_" })
foreach ($f in $folders) { if (-not (Test-Path "$f\game.json")) { Stop-Run "refused: $f has no game.json" } }
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force $Work | Out-Null
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_shake_check.py', 'tests/test_hare_shake_cost.py')
if (-not (Test-Path "$Work\check.json")) {
  Run (@('-m', 'training.experiments.hare.shake_check', '--game-dir') + $folders + @('--stage', "$Work\stage", '--out', "$Work\check.json", '--require-clean'))
}
if (-not (Test-Path "$Work\cost.json")) {
  Run (@('-m', 'training.experiments.hare.shake_cost', '--game-dir') + $folders + @('--stage', "$Work\stage", '--out', "$Work\cost.json",
         '--require-clean', '--ways', '1', '1r', '1fs4', 'k'))
}
Say 'DONE: the measurement checked and its cheaper ways timed'
