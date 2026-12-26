# Counts from saved finds whether two tiles and signals could replace the search of the whole field (follow_first.py).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_follow_first.ps1 -Work <private folder> `
#       -Games "<name>=<path folder>=<table.json>=<rows half 1>=<rows half 2>;<name>=..." [-Python <python.exe>]
#
# The first game chooses the signals, the others are counted once with that choice. From a clean Git checkout, as a job of the
# worker's queue (training/docs/FLEET.md). Processor only, no video.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Games,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Start-Step([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Say 'refused: not a clean Git checkout'; exit 2 }
Say "code $(& git rev-parse HEAD)"
New-Item -ItemType Directory -Force $Work | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Start-Step @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_follow_first.py')
Start-Step (@('-m', 'training.experiments.hare.follow_first', '--game') + @($Games -split ';' | ForEach-Object { $_.Trim() }) +
  @('--out', "$Work\follow-first.json", '--require-clean'))
Say 'DONE'
