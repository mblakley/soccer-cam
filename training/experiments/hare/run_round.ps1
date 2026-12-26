# One training round on a GPU worker: build the training set, then train and score each arm.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_round.ps1 `
#       -Spec <spec.json> -Work <private folder> -Server <GPU server> `
#       -Practice '<team folder>\<game folder>','...'
#
# Run it from a clean Git checkout set up with `uv sync --frozen --extra ml`, as a job of the
# worker's queue (training/docs/FLEET.md). The
# account must be able to open the server's shares. Two arms are trained on the same data:
# "with" the checked wrong finds, and "without" them (-Drop). With -BallPx 10,6 the arms are "sized10",
# "sized6" (crops shrunk until the expected ball is about that wide) and "plain" instead. Each finished model is scored on the
# practice games, which must not be in the spec; held-out games are never scored here.
# -Unpacked keeps the training windows as plain pixels in <Work>\unpacked (about 5 MB a sample): the same
# training, but they are unpacked only once. Delete that folder after the round.
# -NoneNear trains one arm on the finished data of <Work>: "none", like "plain" but without the machine-made positions near
# the camera (reference_check.py none writes the list, <Work>\none-near.json). Compare it with "plain" of the same seeds.
# Safe to run again: finished models and scores are kept, an unfinished one is set aside.
param(
  [Parameter(Mandatory)][string]$Spec,
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string[]]$Practice,
  [int[]]$Seeds = @(0, 1, 2),
  [string]$Drop = 'checked,screened',
  [string[]]$BallPx = @(),
  [string]$Python,
  [int]$Workers = 8,
  [switch]$Unpacked,
  [switch]$NoneNear,
  [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
# `powershell -File` hands over a comma list as one string
$Practice = @($Practice | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$BallPx = @($BallPx | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$arms = if ($BallPx) { @($BallPx | ForEach-Object { "sized$_" }) + 'plain' } else { 'with', 'without' }
if ($NoneNear) { $arms = @('none') }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Run([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u -m @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Say 'refused: not a clean Git checkout'; exit 2 }
Say "code $(& git rev-parse HEAD)"

$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"

# everything a later step needs, checked before the first long one
& $Python -c "import av, cv2, onnx, onnxruntime, torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'onnx', onnx.__version__)"
if ($LASTEXITCODE -ne 0) { Say 'refused: the Python environment cannot train and export a model'; exit 2 }

# the game registry and build specs name videos as F:\..., the server's own drive letter
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try {
  $held = '--holdout', 'training/holdouts/hare.json',
          '--registry', 'F:\training_data\game_registry.json',
          '--holdout-sets-dir', "\\$Server\training\far_label"
  $games = @($Practice | ForEach-Object { "F:\$_" })
  $trained = @((Get-Content $Spec -Raw | ConvertFrom-Json).games | ForEach-Object { $_.game_id })
  foreach ($g in $games) {
    $id = (Get-Content "$g\game.json" -Raw | ConvertFrom-Json).game_id
    if ($trained -contains $id) { Say "refused: practice game $id is in the training spec"; exit 2 }
  }

  $data = Join-Path $Work 'data'
  $without = Join-Path $Work 'none-near.json'
  if ($NoneNear) {
    if (-not (Test-Path "$data\manifest.json")) { Say 'refused: -NoneNear needs finished data'; exit 2 }
    if (-not (Test-Path $without)) { Run @('training.experiments.hare.reference_check', 'none', '--data', $data, '--out', $without) }
  } else { Run (@('training.experiments.hare.build_clips', '--spec', $Spec, '--out', $data,
         '--stage', (Join-Path $Work 'stage'), '--hwaccel') + $held) }
  if ($BuildOnly) { Say 'DONE: build only'; exit 0 }

  foreach ($seed in $Seeds) {
    foreach ($arm in $arms) {
      $out = Join-Path $Work "runs\${arm}_s$seed"
      if (-not (Test-Path "$out\manifest.json")) {
        if (Test-Path $out) { Rename-Item $out "$(Split-Path $out -Leaf).unfinished-$(Get-Date -Format HHmmss)" }
        $a = @('training.experiments.hare.train', '--data', $data, '--out', $out,
               '--holdout', 'training/holdouts/hare.json', '--epochs', '30', '--crop', '256',
               '--workers', "$Workers", '--seed', "$seed", '--require-clean')
        if ($Unpacked) { $a += '--unpacked', (Join-Path $Work 'unpacked') }
        if ($arm -eq 'none') { $a += '--selection', $without }
        if ($arm -eq 'without') { $a += '--drop-label', $Drop }
        if ($arm -match '^sized(.+)$') { $a += '--ball-px', $Matches[1] }
        Run $a
      }
      $score = Join-Path $Work "scores\${arm}_s$seed"
      if (-not (Test-Path "$score\total.json")) {
        if (Test-Path $score) { Rename-Item $score "$(Split-Path $score -Leaf).unfinished-$(Get-Date -Format HHmmss)" }
        Run (@('training.experiments.hare.field_score', '--game-dir') + $games +
             @('--run', $out, '--stage', (Join-Path $Work 'stage'), '--out', $score,
               '--threads', '8', '--require-clean'))
      }
      Say "DONE $arm seed $seed"
    }
  }
  Say 'DONE: round finished'
} finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
