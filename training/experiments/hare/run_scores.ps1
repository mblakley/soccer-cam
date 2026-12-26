# Trained models scored at every mark of the practice games, on another machine than the one that trains (run_round.ps1 -Publish).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_scores.ps1 -Work <private folder> -From <folder of models> `
#       -Models '<model>,...' -Videos F:\ -Practice '<team folder>\<game folder>,...' [-WaitMinutes 120]
#
# -Margin: finds are kept up to so many px outside the field (arms_at_marks.py --within makes the table of a narrower one from the same scores).
# -Batch: so many crops at once instead of one by one, much faster; the finds are the same but for rounding (look_speed.py).
# <From>\<model> holds hare.onnx and manifest.json; the manifest comes last, so a model is there when its manifest is. With -WaitMinutes the
# job waits that long for each. The model is copied to <Work>\runs\<model> and scored as run_round.ps1 scores it, into <Work>\scores\<model>.
# Safe to run again: finished scores are kept if they are of the same model. Clips are copied one at a time to <Work>\stage, checked, and
# deleted there; nothing is written to -Videos or -From. From a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md).
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$From,
  [Parameter(Mandatory)][string]$Models,
  [Parameter(Mandatory)][string]$Videos,
  [Parameter(Mandatory)][string]$Practice,
  [int]$WaitMinutes = 0,
  [int]$Margin = 100,
  [int]$Batch = 0,
  [string]$Provider = 'CUDAExecutionProvider',
  [double]$KeepFreeGB = 100,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
# the graphics card's part of onnxruntime takes its libraries from there
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"
$env:PYTHONPATH = $repo
$env:PYTHONDONTWRITEBYTECODE = '1'

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
. "$PSScriptRoot\copy_clip.ps1"

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
$games = @($Practice -split ',' | Where-Object { $_ } | ForEach-Object { Join-Path $Videos $_ })
foreach ($g in $games) { if (-not (Test-Path -LiteralPath "$g\game.json")) { Stop-Run "refused: no game.json in $g" } }

foreach ($name in @($Models -split ',' | Where-Object { $_ })) {
  $until = (Get-Date).AddMinutes($WaitMinutes)
  if (-not (Test-Path -LiteralPath "$From\$name\manifest.json")) { Say "waits for $name until $($until.ToString('HH:mm'))" }
  while (-not (Test-Path -LiteralPath "$From\$name\manifest.json")) {
    if ((Get-Date) -ge $until) { Stop-Run "refused: $name is not in $From" }
    Start-Sleep -Seconds 20
  }
  $free = (Get-PSDrive (Split-Path $Work -Qualifier).TrimEnd(':')).Free / 1GB
  if ($free -lt $KeepFreeGB + 5) { Stop-Run "refused: only $([math]::Round($free)) GB free" }
  $run = "$Work\runs\$name"
  $score = "$Work\scores\$name"
  New-Item -ItemType Directory -Force $run | Out-Null
  foreach ($f in 'hare.onnx', 'manifest.json') { Copy-Clip (Get-Item -LiteralPath "$From\$name\$f") "$run\$f" }
  $model = (Get-FileHash -LiteralPath "$run\hare.onnx" -Algorithm SHA256).Hash.ToLower()
  if (Test-Path "$score\total.json") {
    $old = Get-Content "$score\total.json" -Raw | ConvertFrom-Json
    if ($old.onnx_sha256 -ne $model -or $old.margin -ne $Margin) { Stop-Run "refused: $score is of another model or margin" }
    Say "kept: the scores of $name"
    continue
  }
  if (Test-Path $score) { Rename-Item $score "$name.unfinished-$(Get-Date -Format HHmmss)" }
  $a = @('-m', 'training.experiments.hare.field_score', '--game-dir') + $games + @('--run', $run, '--stage', "$Work\stage", '--out', $score,
    '--far', '100000', '--floor', '0.05', '--margin', "$Margin", '--threads', '4', '--provider', $Provider, '--require-clean')
  if ($Batch) { $a += '--batch', "$Batch" }
  Say "run: $($a -join ' ')"
  $start = Get-Date
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  if ($code -ne 0) { Say "FAILED: exit code $code"; exit $code }
  Say "SCORED $name in $([math]::Round(((Get-Date) - $start).TotalMinutes, 1)) minutes"
}
Say 'DONE: scored'
