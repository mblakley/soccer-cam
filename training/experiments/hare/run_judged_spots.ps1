# Detector B, the players and the charge for far finds at the spots a person judged (judged_spots.py; EXPERIMENTS.md).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_judged_spots.ps1 -Work <private folder> `
#       -Server <address> -Games "<folder under video>,<folder under video>" -BModel <B.onnx> -PersonModel <person.onnx> -PersonSha <hex>
#
# Copies one recording at a time and deletes it again. Writes <Work>\judged.json. A few minutes on the graphics chip. From
# a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md).
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Games,
  [Parameter(Mandatory)][string]$BModel,
  [Parameter(Mandatory)][string]$PersonModel,
  [Parameter(Mandatory)][string]$PersonSha,
  [string]$BSha = '0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30',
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
$folders = @($Games -split ',' | ForEach-Object { "\\$Server\video\$($_.Trim())" })
foreach ($p in $folders + @($BModel, $PersonModel)) { if (-not (Test-Path $p)) { Stop-Run "refused: $p is not there" } }
New-Item -ItemType Directory -Force "$Work\stage" | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"   # onnxruntime's CUDA files
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_judged_spots.py',
      'tests/test_hare_swipe_answers.py', 'tests/test_hare_lost_ball.py', 'tests/test_label_store_guard.py',
      'tests/test_decode_rotation_guard.py')
Run (@('-m', 'training.experiments.hare.judged_spots', 'search', '--game-dir') + $folders +
     @('--b-model', $BModel, '--b-sha256', $BSha, '--person-model', $PersonModel, '--person-sha256', $PersonSha,
       '--stage', "$Work\stage", '--out', "$Work\judged.json", '--require-clean'))
Say 'DONE: every judged spot looked at'
