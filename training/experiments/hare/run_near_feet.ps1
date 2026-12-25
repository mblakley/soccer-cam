# Makes a swipe set of the ball at a player's feet near the camera (near_feet.py; README step 2).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_near_feet.ps1 -Work <private folder> `
#       -Server <address> -Games "<folder under video>,<folder under video>" -Run <trained model's folder> `
#       -PersonModel <file> -PersonSha <hex> -Title "<title>"
#
# A trial of eight moments a game runs first. The set lands in <Work>\set: look through it before it goes to the
# labelling server. From a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md).
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Games,
  [Parameter(Mandatory)][string]$Run,
  [Parameter(Mandatory)][string]$PersonModel,
  [Parameter(Mandatory)][string]$PersonSha,
  [Parameter(Mandatory)][string]$Title,
  [int]$Count = 100,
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
$folders = @($Games -split ',' | ForEach-Object { "\\$Server\video\$($_.Trim())" })
foreach ($p in $folders + @($Run, $PersonModel)) { if (-not (Test-Path $p)) { Stop-Run "refused: $p is not there" } }
New-Item -ItemType Directory -Force "$Work\stage" | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"   # onnxruntime's CUDA files
Start-Step @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_near_feet.py',
             'tests/test_label_holdout.py', 'tests/test_hare.py')
# the game registry names the games as F:\..., the server's own drive letter; the held sets are found through it
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try {
  foreach ($part in 'trial', 'set') {
    if (Test-Path "$Work\$part\manifest.json") { Say "kept: $Work\$part"; continue }
    $a = @('-m', 'training.experiments.hare.near_feet', '--game-dir') + $folders + @('--run', $Run)
    $a += @('--person-model', $PersonModel, '--person-sha256', $PersonSha, '--stage', "$Work\stage", '--title', $Title)
    $a += @('--out', "$Work\$part", '--holdout', 'training/holdouts/hare.json')
    $a += @('--registry', "\\$Server\video\training_data\game_registry.json", '--holdout-sets-dir', "\\$Server\training\far_label", '--require-clean')
    if ($part -eq 'trial') { $a += @('--segments', '1', '--looks', '8', '--count', '10') } else { $a += @('--count', "$Count") }
    Start-Step $a
  }
} finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
Say 'DONE: the set is ready to be looked through'
