# Is it right to charge a find for lying far from the players, and is it better measured on the ground?
# (clip_path.CROWD, lost_ball.py; plan and rule in EXPERIMENTS.md)
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_crowd.ps1 `
#       -Work <private folder> -ClipWork <work folder of run_clip_finds.ps1> -GameWork <work folder of
#       run_game_path.ps1> [-More <report of lost_ball one>]
#
# Chooses every path again from saved finds, three ways side by side: the clips in <ClipWork> with the hare's
# finds and with Detector B's, and the whole game in <GameWork>\in with the finds saved there. -More adds a report
# of run_game_test.ps1 -Crowd. The rule is applied to the hare's clips, that report and the whole game together;
# clips named in -Aside are measured but left out of it. Runs on the processor only, from a clean Git checkout, as a
# job of the worker's queue (training/docs/FLEET.md). Refuses to start while a model is training. Safe to run
# again: finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$ClipWork,
  [Parameter(Mandatory)][string]$GameWork,
  [string[]]$More = @(),
  [string[]]$Clips = @('p01', 'p03', 'long01', 'fresh1'),
  [string[]]$Aside = @('fresh1'),
  [string[]]$Ways = @('degrees', 'off', 'metres'),
  [int]$Every = 8,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Clips = $Clips -split ','   # a list given with -File arrives as one text
$Aside = $Aside -split ','
$Ways = $Ways -split ','
$More = @($More -split ',' | Where-Object { $_ })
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
. "$PSScriptRoot\run_together.ps1"

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
foreach ($f in $More + @("$GameWork\in\game.json")) { if (-not (Test-Path $f)) { Stop-Run "refused: $f is missing" } }
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_lost_ball.py',
      'tests/test_hare_clip_path.py', 'tests/test_hare_path_score.py', 'tests/test_clip_framer.py',
      'tests/test_homegrown_clip_framer.py')

# the ways side by side, then their report
function Compare-Ways([string]$name, [string[]]$video, [string[]]$players, [string[]]$finds, [string]$marks, [string]$play) {
  $report = "$Work\reports\$name.json"
  if (Test-Path $report) { Say "kept: $report"; return }
  $calls = @()
  foreach ($w in $Ways) {
    $o = "$Work\out\$name-$w"
    if (Test-Path "$o\marks.json") { continue }   # clip_path writes it last
    if (Test-Path $o) { Rename-Item $o "$name-$w.unfinished-$(Get-Date -Format HHmmss)" }
    $calls += , (@('-m', 'training.experiments.hare.clip_path') + $video + @('--players') + $players + @('--finds') + $finds +
      @('--every', "$Every", '--spare-seconds', '10', '--crowd', $w, '--out', $o, '--require-clean'))
  }
  Run-Together $calls "$Work\logs\$name"
  if (-not $marks) { $marks = "$Work\out\$name-$($Ways[0])\marks.json" }
  $a = @('-m', 'training.experiments.hare.lost_ball', 'one', '--work') + @($Ways | ForEach-Object { "$Work\out\$name-$_" })
  $a += @('--marks', $marks, '--players') + $players + @('--finds') + $finds
  if ($play) { $a += '--play', $play }
  Run ($a + @('--out', $report, '--require-clean'))
}
foreach ($c in $Clips) {
  $i = "$ClipWork\in\$c"
  $video = @('--case', "$i\case.json", '--frame-map', "$i\map.json", '--field', "$i\field_polygon.json")
  $marks = if (Test-Path "$i\marks.json") { "$i\marks.json" } else { '' }
  Compare-Ways "hare-$c" $video @("$i\players.json") @("$ClipWork\finds\$c.json") $marks ''
  Compare-Ways "b-$c" $video @("$i\players.json") @("$i\b.json") $marks ''
}
$in = "$GameWork\in"
$rows = @(Get-ChildItem $in -Filter 'rows-*.json' | Sort-Object Name | ForEach-Object FullName)
$game = Get-Content "$in\game.json" -Raw | ConvertFrom-Json
[IO.File]::WriteAllText("$Work\field_polygon.json", (@{ polygon = $game.field_polygon } | ConvertTo-Json -Compress -Depth 5))
$offset = @{}
foreach ($s in $game.segments) { $offset[$s.seg] = $s.global_offset }
$halves = @(foreach ($p in $game.game_state) {
  if ($p.phase -match '_half$') { "$($offset[$p.start[0]] + $p.start[1]):$($offset[$p.end[0]] + $p.end[1])" }
})
if ($halves.Count -ne 2) { Stop-Run 'refused: the game has no two halves' }
Compare-Ways 'b-game' @('--game-dir', $in, '--field', "$Work\field_polygon.json") $rows $rows '' ($halves -join ',')

$together = @($Clips | Where-Object { $_ -notin $Aside } | ForEach-Object { "$Work\reports\hare-$_.json" }) + $More
$clipsOnly = @($Clips | Where-Object { $_ -notin $Aside } | ForEach-Object { "$Work\reports\b-$_.json" })
foreach ($t in @{ name = 'rule'; files = $together + @("$Work\reports\b-game.json") }, @{ name = 'hare'; files = $together }, @{ name = 'b'; files = $clipsOnly }) {
  if (Test-Path "$Work\$($t.name).json") { Say "kept: $($t.name)"; continue }
  Run (@('-m', 'training.experiments.hare.lost_ball', 'total', '--reports') + $t.files + @('--out', "$Work\$($t.name).json", '--require-clean'))
}
Say 'DONE: every way measured; the rule is in rule.json'
