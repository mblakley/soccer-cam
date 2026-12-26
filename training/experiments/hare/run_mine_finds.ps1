# A model's own wrong finds, and random places in the same zones of the same frames, as training examples (mine_finds.py cut and sheet).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_mine_finds.ps1 -Work <private folder> `
#       -HareDir <trained model's folder> -Second <Detector B's onnx> -Videos F:\ -Games '<team folder>\<game folder>,...' -HoldBack '<game id>,...' [-Trial 40]
#
# With -Trial only so many marks of the first game are done, into <Work>\trial, for the time of a frame.
# Without it every game goes to <Work>\mined\<game id>; a finished game is kept if the same commit made it, else the run stops. Then
# <Work>\sheet has 60 of the mined squares at random, for the reader who says whether a ball can be seen in them.
# Clips are copied one at a time from -Videos to <Work>\stage and deleted there; nothing is written to -Videos.
# From a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Refuses to start while a model is training.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$HareDir,
  [Parameter(Mandatory)][string]$Second,
  [Parameter(Mandatory)][string]$Videos,
  [Parameter(Mandatory)][string]$Games,
  [string]$HoldBack,
  [int]$Trial = 0,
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

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Run([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}
function Check-Disk {
  $free = (Get-PSDrive (Split-Path $Work -Qualifier).TrimEnd(':')).Free / 1GB
  if ($free -lt $KeepFreeGB + 15) { Stop-Run "refused: only $([math]::Round($free)) GB free" }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
$sha = & git rev-parse HEAD
Say "code $sha"
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
$list = @($Games -split ',' | Where-Object { $_ } | ForEach-Object { Join-Path $Videos $_ })
foreach ($g in $list) { if (-not (Test-Path -LiteralPath "$g\game.json")) { Stop-Run "refused: no game.json in $g" } }
New-Item -ItemType Directory -Force $Work | Out-Null
$common = @('--run', $HareDir, '--second', $Second, '--stage', "$Work\stage", '--holdout', 'training/holdouts/hare.json',
  '--provider', $Provider, '--require-clean')
Check-Disk
if ($Trial) {
  $id = (Get-Content -LiteralPath "$($list[0])\game.json" -Raw | ConvertFrom-Json).game_id
  if (Test-Path "$Work\trial\$id") { Rename-Item "$Work\trial\$id" "$id.before-$(Get-Date -Format HHmmss)" }
  Run (@('-m', 'training.experiments.hare.mine_finds', 'cut', '--game-dir', $list[0], '--out', "$Work\trial", '--trial', "$Trial") + $common)
  Say 'DONE: trial'
  exit 0
}
foreach ($g in $list) {
  $id = (Get-Content -LiteralPath "$g\game.json" -Raw | ConvertFrom-Json).game_id
  $done = "$Work\mined\$id\DONE"
  if (Test-Path $done) {
    if (-not (Select-String -LiteralPath $done -SimpleMatch $sha -Quiet)) { Stop-Run "refused: $id was made by another commit" }
    Say "kept: $id"
    continue
  }
  Check-Disk
  Run (@('-m', 'training.experiments.hare.mine_finds', 'cut', '--game-dir', $g, '--out', "$Work\mined") + $common)
}
if (Test-Path "$Work\sheet") { Rename-Item "$Work\sheet" "sheet.before-$(Get-Date -Format HHmmss)" }
Run (@('-m', 'training.experiments.hare.mine_finds', 'sheet', '--mined', "$Work\mined", '--out', "$Work\sheet", '--hold-back') + @($HoldBack -split ',' | Where-Object { $_ }))
Say 'DONE: mined'
