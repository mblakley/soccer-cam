# Choose the ball's path over a whole recorded game from finds that were saved earlier, and score it.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_game_path.ps1 `
#       -Work <private folder> [-Every 8,16,4]
#
# <Work>\in holds the game's game.json and ball_labels.jsonl, and rows-*.json: the saved finds and players,
# frames counted over the whole game. Uses one processor core and no graphics card, from a clean Git
# checkout, as a job of the worker's queue (training/docs/FLEET.md). Refuses to start while a model is
# training. Safe to run again: finished paths are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [string[]]$Every = @('8', '16', '4'),
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Every = $Every -split ','   # a list given with -File arrives as one text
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
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
$in = "$Work\in"
$rows = @(Get-ChildItem $in -Filter 'rows-*.json' | Sort-Object Name | ForEach-Object FullName)
if (-not $rows) { Stop-Run "refused: no rows-*.json in $in" }
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'

Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_clip_path.py', 'tests/test_hare_path_score.py')

$game = Get-Content "$in\game.json" -Raw | ConvertFrom-Json
$field = "$Work\field_polygon.json"
[IO.File]::WriteAllText($field, (@{ polygon = $game.field_polygon } | ConvertTo-Json -Compress -Depth 5))
$offset = @{}
foreach ($s in $game.segments) { $offset[$s.seg] = $s.global_offset }
$halves = foreach ($p in $game.game_state) {
  if ($p.phase -match '_half$') { "$($offset[$p.start[0]] + $p.start[1]):$($offset[$p.end[0]] + $p.end[1])" }
}
if (@($halves).Count -ne 2) { Stop-Run 'refused: the game has no two halves' }
foreach ($e in $Every) {
  $o = "$Work\out\every-$e"
  if (Test-Path "$o\path.json") { Say "kept: $o"; continue }
  if (Test-Path "$o\marks.json") { Say "kept, only to be scored: $o" }   # clip_path writes it last
  else {
    if (Test-Path $o) { Rename-Item $o "every-$e.unfinished-$(Get-Date -Format HHmmss)" }
    Run (@('-m', 'training.experiments.hare.clip_path', '--game-dir', $in, '--field', $field, '--players') + $rows +
         @('--finds') + $rows + @('--every', $e, '--out', $o, '--require-clean'))
  }
  Run @('-m', 'training.experiments.hare.path_score', '--work', $o, '--marks', "$o\marks.json",
        '--play', ($halves -join ','), '--out', "$o\path.json", '--sightings', "$o\sightings.json", '--require-clean')
}
Say 'DONE: every path chosen and scored'
