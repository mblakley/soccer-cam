# Is the "release" path of run_game_test.ps1 what the released version really does? (release_check.py; the settings side
# by side, the rule and the results are in EXPERIMENTS.md, "The release path beside the release itself")
#
# On some minutes of a recorded game:
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_release_check.ps1 `
#       -Work <private folder> -BModel <B.onnx> -PersonModel <person.onnx> -PersonSha <hex> `
#       -Server <GPU server> -Game '<team folder>\<game folder>' -Segment <file name without .mp4> [-First 600] [-Seconds 240]
# On practice clips with saved finds and players:
#       -Clips <folder with one folder a clip: clip.mp4, case.json, map.json, field_polygon.json, players.json, b.json>
#
# The released version is checked out from its tag to <Work>\release, and its own steps search the minutes and choose
# the path. Beside it goes the path of the tools here, from the same minutes: Detector B, players in the whole picture
# and in tiles over the far side. <Work>\check-<name>.json has both side by side. For a game the job fails if they are
# not the same. Clips are only compared, because their saved players are what is in question. Reads no marks. Runs
# from a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$BModel,
  [Parameter(Mandatory)][string]$PersonModel,
  [Parameter(Mandatory)][string]$PersonSha,
  [string]$BSha = '0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30',
  [string]$Tag = 'v0.6.1',
  [string]$Server,
  [string]$Game,
  [string]$Segment,
  [int]$First = 600,
  [double]$Seconds = 240,
  [string]$Clips,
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
if ([bool]$Clips -eq [bool]($Server -and $Game -and $Segment)) { Stop-Run 'refused: give -Clips, or -Server, -Game and -Segment' }
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
if ((Get-FileHash $BModel).Hash -ne $BSha) { Stop-Run 'refused: this is not the released Detector B' }
if ((Get-FileHash $PersonModel).Hash -ne $PersonSha) { Stop-Run 'refused: this is not the released player model' }
$release = "$Work\release"
if (-not (Test-Path "$release\video_grouper")) {
  & git worktree prune
  & git worktree add -q --force --detach $release $Tag
  if ($LASTEXITCODE -ne 0) { Stop-Run "refused: no checkout of $Tag" }
}
$at = & git -C $release rev-parse HEAD
if ($at -ne (& git rev-parse "$Tag^{commit}")) { Stop-Run "refused: $release is not $Tag" }
if (& git -C $release status --porcelain) { Stop-Run "refused: $release was changed" }
$shipped = & git -C $release show 'HEAD:video_grouper/models/person.onnx' | Select-String 'sha256:(\w+)'
if ($shipped.Matches[0].Groups[1].Value -ne $PersonSha) { Stop-Run "refused: $Tag ships another player model" }
Say "code $(& git rev-parse HEAD), beside $Tag at $at"
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"
$env:PYTHONPATH = $repo
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_release_check.py',
      'tests/test_far_person_rows.py', 'tests/test_hare_clip_path.py', 'tests/test_homegrown_clip_framer.py',
      'tests/test_decode_rotation_guard.py')
$check = 'training.experiments.hare.release_check'

# the released steps on <folder>\clip.mp4
function Start-Release([string]$folder) {
  if (Test-Path "$folder\clip-framer-camera-path.json") { Say "kept: the release's path in $folder"; return }
  $env:PYTHONPATH = $release   # -P: nothing from the folder of the script itself
  Run @('-P', "$repo\training\experiments\hare\release_check.py", 'product', '--checkout', $release, '--clip', "$folder\clip.mp4",
        '--field', "$folder\field_polygon.json", '--model', $BModel, '--person-model', $PersonModel)
  $env:PYTHONPATH = $repo
}
# the path of the tools here
function Select-Path([string]$folder, [string]$finds, [string]$players, [string]$out) {
  if (Test-Path "$out\marks.json") { Say "kept: $out"; return }
  if (Test-Path $out) { Rename-Item $out "$(Split-Path $out -Leaf).unfinished-$(Get-Date -Format HHmmss)" }
  Run @('-m', 'training.experiments.hare.clip_path', '--case', "$folder\case.json", '--frame-map', "$folder\map.json",
        '--field', "$folder\field_polygon.json", '--players', $players, '--finds', $finds, '--every', '4',
        '--framing', 'wide45', '--out', $out, '--require-clean')
}

if ($Clips) {
  foreach ($c in Get-ChildItem $Clips -Directory) {
    if (Test-Path "$Work\check-$($c.Name).json") { Say "kept: $($c.Name)"; continue }
    $here = "$Work\$($c.Name)"
    New-Item -ItemType Directory -Force $here | Out-Null
    foreach ($f in 'clip.mp4', 'case.json', 'map.json', 'field_polygon.json') { Copy-Item "$($c.FullName)\$f" "$here\$f" -Force }
    Start-Release $here
    Run @('-m', $check, 'compare', '--product', $here, '--finds', "$($c.FullName)\b.json", '--players', "$($c.FullName)\players.json",
          '--field', "$here\field_polygon.json", '--out', "$Work\check-$($c.Name).json", '--require-clean')
  }
} else {
  $here = "$Work\minutes"
  if (-not (Test-Path "$here\map.json")) {
    if (Test-Path $here) { Rename-Item $here "minutes.unfinished-$(Get-Date -Format HHmmss)" }
    $source = "\\$Server\video\$Game"
    Copy-Item "$source\game.json" "$Work\game.json" -Force
    Copy-Item "$source\$Segment.mp4" "$Work\$Segment.mp4" -Force
    Run @('-m', $check, 'make', '--game-json', "$Work\game.json", '--recording', "$Work\$Segment.mp4", '--first', "$First",
          '--seconds', "$Seconds", '--out', $here)
    Remove-Item -LiteralPath "$Work\$Segment.mp4"
  }
  $n = (Get-Content "$here\game.json" -Raw | ConvertFrom-Json).segments[0].frames
  if (-not (Test-Path "$Work\seen.json")) {
    Run @('-m', 'training.cli.b_person_rows', '--game-json', "$here\game.json", '--segments-dir', $here, '--b-model', $BModel,
          '--b-sha256', $BSha, '--person-model', $PersonModel, '--person-sha256', $PersonSha, '--start', '0', '--end', "$n",
          '--stride', '4', '--output', "$Work\seen.json")
  }
  if (-not (Test-Path "$Work\rows.json")) {
    Run @('-m', 'training.cli.far_person_rows', '--game-json', "$here\game.json", '--segments-dir', $here,
          '--person-model', $PersonModel, '--person-sha256', $PersonSha, '--observations', "$Work\seen.json",
          '--start', '0', '--end', "$n", '--output', "$Work\rows.json")
  }
  Start-Release $here
  Select-Path $here "$Work\rows.json" "$Work\rows.json" "$Work\ours"
  Select-Path $here "$Work\rows.json" "$Work\seen.json" "$Work\ours-whole-picture-only"
  Run @('-m', $check, 'compare', '--product', $here, '--finds', "$Work\rows.json", '--players', "$Work\rows.json",
        '--field', "$here\field_polygon.json", '--ours', "$Work\ours", '--before', "$Work\ours-whole-picture-only",
        '--out', "$Work\check-game.json", '--require-clean')
}
& git worktree remove --force $release
Say 'DONE: the release is compared; its checkout is removed'
