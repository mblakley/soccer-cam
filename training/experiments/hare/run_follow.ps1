# Follow the ball through one camera segment twice, and count where each mark is lost.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_follow.ps1 `
#       -Game '<team folder>\<game folder>' -Segment <name> -Work <private folder> -Server <GPU server> `
#       -HareDir <run folder> -DetectorB <B.onnx> -FieldModel <field_outline.onnx>
#
# "before" answers a lost ball as the earlier films did, "field" with the hare over the whole field.
# Everything else is equal. Runs on the processor only, from a clean Git checkout set up with
# `uv sync --frozen --extra ml`, as a job of the worker's queue (training/docs/FLEET.md).
#
# It checks itself before the long part: small tests, then both ways on the first -TrialSeconds of
# the segment. Every film has a time limit and is stopped, with its child processes, when it is over.
# -PersonModel is for a PC whose Git has no large-file support: its checkout holds a small placeholder
# instead of the player model. Its checksum is checked either way.
# It refuses to start while a model is training. Development games only: a held-out game is refused.
# Safe to run again: finished films are kept, an unfinished one is set aside.
param(
  [Parameter(Mandatory)][string]$Game,
  [Parameter(Mandatory)][string]$Segment,
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$HareDir,
  [Parameter(Mandatory)][string]$DetectorB,
  [Parameter(Mandatory)][string]$FieldModel,
  [string]$PersonModel,
  [int]$TrialSeconds = 15,
  [int]$TrialLimitMinutes = 10,
  [int]$LimitMinutes = 60,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
if (-not $PersonModel) { $PersonModel = "$repo\video_grouper\models\person.onnx" }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Run([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}

function Film([string]$source, [string]$out, [string]$way, [int]$minutes) {
  if (Test-Path "$out\cpu-receipt.json") {
    if ((Get-Content "$out\cpu-receipt.json" -Raw | ConvertFrom-Json).processing_seconds) { Say "kept: $out"; return }
  }
  if (Test-Path $out) { Rename-Item $out "$(Split-Path $out -Leaf).unfinished-$(Get-Date -Format HHmmss)" }
  $a = @('-u', '-m', 'training.experiments.hare.film_cpu', "`"$source`"", "`"$out`"",
         '--hare-dir', "`"$HareDir`"", '--detector-b', "`"$DetectorB`"", '--field-model', "`"$FieldModel`"",
         '--person-model', "`"$PersonModel`"",
         '--hold-exterior', '--limit-camera-holds', '--play-guide', '--require-clean')
  if ($way -eq 'field') { $a += '--field-search' }
  Say "film $way, at most $minutes min: $out"
  $log = "$out.log"
  $p = Start-Process $Python -ArgumentList $a -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  $null = $p.Handle   # without this the exit code is lost once the process has ended
  if (-not $p.WaitForExit($minutes * 60000)) {
    & taskkill.exe /PID $p.Id /T /F | Out-Null
    Stop-Run "FAILED: $way was not finished after $minutes min and was stopped"
  }
  $p.WaitForExit()
  Get-Content $log -Tail 3
  if ($p.ExitCode -ne 0) {
    Get-Content "$log.err" -Tail 15
    Stop-Run "FAILED: $way ended with exit code $($p.ExitCode)"
  }
  $r = Get-Content "$out\cpu-receipt.json" -Raw | ConvertFrom-Json
  if ($way -eq 'field' -and -not $r.field_passes) { Stop-Run 'FAILED: the hare never searched the field' }
  Say ("{0}: {1} frames, {2:n0} s, field searches {3} in {4:n0} s" -f $way, $r.frame_count, $r.processing_seconds, $r.field_passes, $r.field_pass_seconds)
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
foreach ($f in "$HareDir\hare.onnx", "$HareDir\manifest.json", $DetectorB, $FieldModel, $PersonModel) {
  if (-not (Test-Path $f)) { Stop-Run "refused: $f is missing" }
}

$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force "$Work\game" | Out-Null
Run @('-c', 'import sys; from pathlib import Path; from training.experiments.hare.film_cpu import WEIGHTS, digest; sys.exit(digest(Path(sys.argv[1])) != WEIGHTS[sys.argv[2]])', $PersonModel, 'person')

Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_path_score.py', 'tests/test_hare_film_cpu.py',
      'tests/test_hare_follow_score.py', 'tests/test_hare_film_tracking.py',
      'tests/test_hare_film_score.py', 'tests/test_hare_field_score.py')

$from = "\\$Server\video\$Game"
$id = (Get-Content "$from\game.json" -Raw | ConvertFrom-Json).game_id
if ((Get-Content 'training\holdouts\hare.json' -Raw) -match [regex]::Escape($id)) { Stop-Run "refused: $id is held out" }
$video = "$Work\game\$Segment.mp4"
Copy-Item "$from\game.json", "$from\ball_labels.jsonl" "$Work\game" -Force
if (-not (Test-Path $video)) {
  Copy-Item "$from\$Segment.mp4" "$video.part"
  Rename-Item "$video.part" "$Segment.mp4"
}
if ((Get-FileHash $video).Hash -ne (Get-FileHash "$from\$Segment.mp4").Hash) { Stop-Run 'refused: the copied video differs' }

$trial = "$Work\trial.mp4"
if (-not (Test-Path $trial)) {
  Run @('-c', "import asyncio, sys; from video_grouper.utils.ffmpeg_utils import trim_video as t; sys.exit(not asyncio.run(t(sys.argv[1], sys.argv[2], '0', sys.argv[3])))", $video, $trial, "$TrialSeconds")
}
foreach ($way in 'before', 'field') { Film $trial "$Work\trial-$way" $way $TrialLimitMinutes }
Say 'the trial is fine; now the whole segment'
foreach ($way in 'before', 'field') { Film $video "$Work\$way" $way $LimitMinutes }
foreach ($way in 'before', 'field') {
  $out = "$Work\$way-score.json"
  if (Test-Path $out) { Say "kept: $out"; continue }
  Run @('-m', 'training.experiments.hare.follow_score', '--work', "$Work\$way", '--game-dir', "$Work\game",
        '--segment', $Segment, '--out', $out, '--require-clean')
}
foreach ($way in 'before', 'field') {
  $out = "$Work\$way-path.json"
  if (Test-Path $out) { Say "kept: $out"; continue }
  Run @('-m', 'training.experiments.hare.path_score', '--work', "$Work\$way", '--marks', "$Work\$way-score.json",
        '--out', $out, '--sightings', "$Work\$way-sightings.json", '--require-clean')
}
Say 'DONE: both ways counted'
