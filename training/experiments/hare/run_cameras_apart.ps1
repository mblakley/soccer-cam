# Lists the stretches in which two versions' cameras point to different places and draws the pictures for two judges
# (cameras_apart.py). Paths, tables and marks were made by run_game_versions.ps1; nothing is searched or chosen again.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_cameras_apart.ps1 -Work <private folder> `
#       -Paths <folder with out\, table-*.json and rows-*\> -Ours <version> -Server <address> `
#       -Games "<name>=<folder under video>;<name>=<folder under video>" [-Also "<version>,<version>"] [-Draw]
#
# Without -Draw it only counts. With it, <Work>\test\pictures holds the pictures and <Work>\test\private the list and the key:
# no judge gets a path to the second. From a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md).
# Processor only.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Paths,
  [Parameter(Mandatory)][string]$Ours,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Games,
  [string]$Also = '',
  [switch]$Draw,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Start-Step([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
$given = @()
foreach ($g in $Games -split ';') {
  $name, $folder = $g.Trim() -split '=', 2
  $all = "\\$Server\video\$folder", "$Paths\out\$name", "$Paths\table-$name.json", "$Paths\rows-$name"
  foreach ($p in $all) { if (-not (Test-Path -LiteralPath $p)) { Stop-Run "refused: $p is not there" } }
  $given += "$name=$($all -join '=')"
}
New-Item -ItemType Directory -Force "$Work\stage" | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Start-Step @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_cameras_apart.py', 'tests/test_hare_apart_answers.py')
# the game registry names the games as F:\..., the server's own drive letter; the held sets are found through it
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try {
  $common = @('--game') + $given + @('--ours', $Ours, '--holdout', 'training/holdouts/hare.json', '--registry',
    "\\$Server\video\training_data\game_registry.json", '--holdout-sets-dir', "\\$Server\training\far_label")
  if ($Also) { $common += @('--also') + @($Also -split ',' | ForEach-Object { $_.Trim() }) }
  if ($Draw) {
    Start-Step (@('-m', 'training.experiments.hare.cameras_apart', 'draw') + $common + @('--stage', "$Work\stage", '--out', "$Work\test", '--require-clean'))
  } else {
    Start-Step (@('-m', 'training.experiments.hare.cameras_apart', 'count') + $common)
  }
} finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
Say 'DONE'
