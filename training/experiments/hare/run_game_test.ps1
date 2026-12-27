# Compare the ball's path from the hare's finds with Detector B's and the reference's over a recorded game.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_game_test.ps1 `
#       -Work <private folder> -Server <GPU server> -Game '<team folder>\<game folder>' `
#       -HareDir <the kept hare's run> -BModel <B.onnx> -PersonModel <person.onnx> [-Every 8]
#
# Searches the two halves with both finders, looks for players as the product does (once in the whole picture,
# <Work>\rows\seen-h?.json, and in tiles over the far side, <Work>\rows\b-h?.json), chooses both paths with balls lying still beside
# the field left out, and scores them on the game's human marks: <Work>\out\{hare,b,reference}\path.json. The
# reference detector's saved finds lie beside the game and go through the same path chooser. Then it counts
# how often the ball is in the hare film's picture, and game_compare.py applies the rules: <Work>\compare.json.
# The game's recordings are copied to <Work>\segments first and deleted again at the end. For a held-out game this is a
# measurement, never a setting: fix every setting before. -Framing names one of clip_path.FRAMINGS for the
# hare's film. -Batch 16 runs the hare on 16 crops at once (run_look_speed.ps1 measures it). The three paths are
# chosen side by side. -TrialMinutes 2 takes two stretches of two minutes from the start of the first half in place
# of the halves, and plans nothing else, to try the script on a practice game; its scores mean nothing.
# -Stretches 9240:10440,17300:18500 takes two given stretches of frames in place of the halves in the same way.
# -Crowd off,metres also chooses the hare's path with these other ways to charge finds far from the players
# (clip_path.CROWD), as <Work>\out\hare-<way>. <Work>\lost-<finder>.json says of every lost mark and long loss
# whether the ball was among the finds, and compares those ways (lost_ball.py). <Work>\causes-<path>.json lists every
# stretch off the ball with its cause, the costliest cause first (loss_causes.py).
# -Release adds the path of the released version 0.6.1: Detector B every 4 frames, its wider view, no rule for balls
# lying still. Then <Work>\table.json compares all paths (game_table.py), and <Work>\films has three passages of a
# minute, drawn from the hare's path (-Film names another) and from the released version's. Runs from
# a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md); its account must be able to open
# the server's shares. Refuses to start while a model is training. Safe to run again: finished parts are kept.
# Between searching and choosing, instrument_check.py refuses too few players, missing marks, a wrong speed or recording
# and a path chooser that has changed: <Work>\instrument-<finder>.json.
# -SearchOnly hare,b searches with these finders and stops: no marks are copied, no path is chosen, nothing is scored.
# For a held-out game, whose finds can be made before the way of choosing is fixed.
# -BatchCheck 45 searches every 45th look of the first half again with the hare, crop by crop, and stops the run if the finds in batches
# differ (look_speed.py: a find of 0.05 or more lacks a partner within 1 px and 0.01 at more than 1 in 100, or a best find changed)
# or if fewer than 500 such finds were there to compare.
# -Strips searches the same area with the hare in a few wide pieces in place of crops (field_score.py --strips); no -Batch with it.
# -StripHigh and -StripOverlap are the pieces' height and what two of them share, px.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Game,
  [Parameter(Mandatory)][string]$HareDir,
  [Parameter(Mandatory)][string]$BModel,
  [Parameter(Mandatory)][string]$PersonModel,
  [string]$BSha = '0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30',
  [Parameter(Mandatory)][string]$PersonSha,
  [int]$Every = 8,
  [double]$SpareSeconds = 10,
  [string]$Framing,
  [double]$TrialMinutes = 0,
  [string[]]$Stretches = @(),
  [string[]]$Crowd = @(),
  [switch]$Release,
  [string]$Film = 'hare',
  [string[]]$SearchOnly = @(),
  [int]$Batch = 0,
  [int]$BatchCheck = 0,
  [switch]$Strips,
  [int]$StripHigh = 384,
  [int]$StripOverlap = 64,
  [double]$HareMargin = 100,   # px beyond the outline up to which the hare's finds are kept
  [string]$Provider = 'CUDAExecutionProvider',
  [double]$KeepFreeGB = 60,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Stretches = @($Stretches -split ',' | Where-Object { $_ })   # a list given with -File arrives as one text
$Crowd = @($Crowd -split ',' | Where-Object { $_ })
$SearchOnly = @($SearchOnly -split ',' | Where-Object { $_ })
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
. "$PSScriptRoot\copy_clip.ps1"

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
foreach ($f in "$HareDir\hare.onnx", "$HareDir\manifest.json", $BModel, $PersonModel) {
  if (-not (Test-Path $f)) { Stop-Run "refused: $f is missing" }
}
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"
$seg = "$Work\segments"
New-Item -ItemType Directory -Force $seg, "$Work\rows", "$Work\out" | Out-Null
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_clip_path.py', 'tests/test_hare_path_score.py', 'tests/test_hare_lost_ball.py', 'tests/test_hare_loss_causes.py', 'tests/test_hare_game_compare.py', 'tests/test_hare_field_score.py',
      'tests/test_hare_game_table.py', 'tests/test_hare_clip_film.py', 'tests/test_hare_instrument_check.py', 'tests/test_far_person_rows.py')

$source = "\\$Server\video\$Game"
if ($Strips -and $Batch) { Stop-Run 'refused: batches are for crops, not strips' }
if ($SearchOnly | Where-Object { $_ -notin 'hare', 'b' }) { Stop-Run 'refused: -SearchOnly takes hare and b' }
if ($BatchCheck -and (-not $Batch -or ($SearchOnly -and 'hare' -notin $SearchOnly))) { Stop-Run 'refused: -BatchCheck needs -Batch and the hare' }
$beside = if ($SearchOnly) { @('game.json') } else { @('game.json', 'ball_labels.jsonl', 'autocam_detections.jsonl') }
foreach ($f in $beside) { Copy-Item "$source\$f" "$seg\$f" -Force }
$info = Get-Content "$seg\game.json" -Raw | ConvertFrom-Json
$offset = @{}
foreach ($s in $info.segments) { $offset[$s.seg] = $s.global_offset }
$halves = @(foreach ($p in $info.game_state) {
  if ($p.phase -match '_half$') { , @(($offset[$p.start[0]] + $p.start[1]), ($offset[$p.end[0]] + $p.end[1])) }
})
if ($halves.Count -ne 2) { Stop-Run 'refused: the game has no two halves' }
if ($TrialMinutes -gt 0) {
  Say "a trial of twice $TrialMinutes minutes: the scores mean nothing"
  $long = [int]($TrialMinutes * 60 * $info.segments[0].fps)
  $a = $halves[0][0]
  if ($a + 2 * $long -gt $halves[0][1]) { Stop-Run 'refused: the trial is longer than the first half' }
  $halves = @(@($a, ($a + $long)), @(($a + $long), ($a + 2 * $long)))
}
if ($Stretches) {
  if ($Stretches.Count -ne 2 -or $TrialMinutes -gt 0) { Stop-Run 'refused: -Stretches takes two, and no -TrialMinutes' }
  $halves = @($Stretches | ForEach-Object { , @([int]($_ -split ':')[0], [int]($_ -split ':')[1]) })
}
$part = $TrialMinutes -gt 0 -or $Stretches
@{ polygon = $info.field_polygon } | ConvertTo-Json -Depth 5 | Set-Content "$Work\field_polygon.json" -Encoding Ascii

$copied = @()
foreach ($s in $info.segments) {
  $a = $s.global_offset; $b = $a + $s.frames
  if (-not ($halves | Where-Object { $_[0] - 8 -lt $b -and $_[1] + 8 -gt $a })) { continue }
  $from = Get-Item "$source\$($s.seg).mp4"; $to = "$seg\$($s.seg).mp4"
  # a second copy of a segment lies beside it while the hare searches it
  if (-not (Test-Path $to) -and (Get-PSDrive $Work.Substring(0, 1)).Free - 2 * $from.Length -lt $KeepFreeGB * 1GB) {
    Stop-Run "refused: less than $KeepFreeGB GB would stay free"
  }
  Copy-Clip $from $to
  $copied += $to
}
Say "$($copied.Count) segments are here, each with the checksum of its original"

$ways = @('hare', 'b', 'reference') + @($Crowd | ForEach-Object { "hare-$_" })
if ($Release) {
  if ($Film -notin $ways) { Stop-Run "refused: -Film names no path: $Film" }
  $ways += 'release'
}
$bEvery = if ($Release) { 4 } else { $Every }   # its looks every 8 frames are among those every 4
if ($Every % $bEvery) { Stop-Run 'refused: with -Release, -Every must be a multiple of 4' }
$n = 0
foreach ($h in $halves) {
  $n++
  if ((-not $SearchOnly -or 'hare' -in $SearchOnly) -and -not (Test-Path "$Work\rows\hare-h$n.json")) {
    $call = @('-m', 'training.experiments.hare.clip_finds', '--game-dir', $seg, '--play', "$($h[0]):$($h[1])",
              '--run', $HareDir, '--stage', "$Work\stage", '--every', "$Every", '--provider', $Provider,
              '--out', "$Work\rows\hare-h$n.json", '--require-clean')
    if ($Batch) { $call += '--batch', "$Batch" }
    if ($Strips) { $call += '--strips', '--strip-high', "$StripHigh", '--strip-overlap', "$StripOverlap" }
    if ($HareMargin -ne 100) { $call += '--margin', $HareMargin.ToString([Globalization.CultureInfo]::InvariantCulture) }
    Run $call
  }
  if ($BatchCheck -and $n -eq 1 -and -not (Test-Path "$Work\rows\batch-check.json")) {
    if (-not (Test-Path "$Work\rows\one-by-one-h1.json")) {
      Run @('-m', 'training.experiments.hare.clip_finds', '--game-dir', $seg, '--play', "$($h[0]):$($h[1])",
            '--run', $HareDir, '--stage', "$Work\stage", '--every', "$($Every * $BatchCheck)", '--provider', $Provider,
            '--margin', $HareMargin.ToString([Globalization.CultureInfo]::InvariantCulture),
            '--out', "$Work\rows\one-by-one-h1.json", '--require-clean')
    }
    $o = "$Work\rows\batch-check.unfinished.json"
    if (Test-Path $o) { Remove-Item $o }
    Run @('-m', 'training.experiments.hare.look_speed', '--finds', "$Work\rows\one-by-one-h1.json", "$Work\rows\hare-h1.json",
          '--score', '0.05', '--change', '0.01', '--least-share', '0.99', '--out', $o, '--require-clean')
    Rename-Item $o 'batch-check.json'   # only a check that passed gets this name
  }
  if ((-not $SearchOnly -or 'b' -in $SearchOnly) -and -not (Test-Path "$Work\rows\b-h$n.json")) {
    $first = [math]::Ceiling($h[0] / $Every) * $Every
    if (-not (Test-Path "$Work\rows\seen-h$n.json")) { Run @('-m', 'training.cli.b_person_rows', '--game-json', "$seg\game.json", '--segments-dir', $seg,
          '--b-model', $BModel, '--b-sha256', $BSha, '--person-model', $PersonModel, '--person-sha256', $PersonSha,
          '--start', "$first", '--end', "$($h[1])", '--stride', "$bEvery", '--provider', $Provider,
          '--output', "$Work\rows\seen-h$n.json") }
    # the product also looks for players in tiles over the far side; without them most are missed
    Run @('-m', 'training.cli.far_person_rows', '--game-json', "$seg\game.json", '--segments-dir', $seg,
          '--person-model', $PersonModel, '--person-sha256', $PersonSha, '--observations', "$Work\rows\seen-h$n.json",
          '--start', "$first", '--end', "$($h[1])", '--output', "$Work\rows\b-h$n.json")
  }
}
if ($SearchOnly) {
  foreach ($f in $copied) { Remove-Item -LiteralPath $f }
  Say "DONE: searched with $($SearchOnly -join ' and '); nothing chosen or scored; the copied recordings are deleted"
  exit 0
}
$play = ($halves | ForEach-Object { "$($_[0]):$($_[1])" }) -join ','
# a broken search is refused here, before a path is chosen from it
foreach ($finder in 'hare', 'b') {
  Run @('-m', 'training.experiments.hare.instrument_check', 'check', '--game-dir', $seg, '--field', "$Work\field_polygon.json",
        '--players', "$Work\rows\b-h1.json", "$Work\rows\b-h2.json", '--finds', "$Work\rows\$finder-h1.json", "$Work\rows\$finder-h2.json",
        '--every', "$(if ($finder -eq 'b') { $bEvery } else { $Every })", '--out', "$Work\instrument-$finder.json", '--require-clean')
}
$calls = @()
foreach ($way in $ways) {
  $finder, $charge = $way -split '-', 2
  $finds = if ($finder -eq 'reference') { @("$seg\autocam_detections.jsonl") }
           else { $from = $finder -replace 'release', 'b'; @("$Work\rows\$from-h1.json", "$Work\rows\$from-h2.json") }
  $o = "$Work\out\$way"
  if (Test-Path "$o\path.json") { Say "kept: $o"; continue }
  if (-not (Test-Path "$o\marks.json")) {   # clip_path writes it last
    if (Test-Path $o) { Rename-Item $o "$way.unfinished-$(Get-Date -Format HHmmss)" }
    $call = @('-m', 'training.experiments.hare.clip_path', '--game-dir', $seg, '--field', "$Work\field_polygon.json",
              '--players', "$Work\rows\b-h1.json", "$Work\rows\b-h2.json", '--out', $o, '--require-clean', '--finds') + $finds
    if ($way -eq 'release') { $call += '--every', "$bEvery", '--framing', 'wide45' }
    else {
      $call += '--every', "$Every", '--spare-seconds', "$SpareSeconds"
      if ($Framing) { $call += '--framing', $Framing }
    }
    if ($charge) { $call += '--crowd', $charge }
    if ($part) { $call += '--only', "$($halves[0][0]):$($halves[1][1])" }
    $calls += , $call
  }
}
for ($i = 0; $i -lt $calls.Count; $i += 3) {   # a whole game's path takes over 2 GB, so three at once
  Run-Together @($calls[$i..([math]::Min($i + 2, $calls.Count - 1))]) "$Work\logs"
}
foreach ($way in $ways) {
  $o = "$Work\out\$way"
  if (Test-Path "$o\path.json") { continue }
  Run @('-m', 'training.experiments.hare.path_score', '--work', $o, '--marks', "$o\marks.json", '--play', $play,
        '--out', "$o\path.json", '--sightings', "$o\sightings.json", '--require-clean')
}
foreach ($finder in 'hare', 'b', 'reference') {
  if (Test-Path "$Work\lost-$finder.json") { continue }
  $call = @('-m', 'training.experiments.hare.lost_ball', 'one', '--work', "$Work\out\$finder")
  if ($finder -eq 'hare') { $call += @($Crowd | ForEach-Object { "$Work\out\hare-$_" }) }
  $call += '--marks', "$Work\out\$finder\marks.json", '--players', "$Work\rows\b-h1.json", "$Work\rows\b-h2.json"
  if ($finder -ne 'reference') { $call += '--finds', "$Work\rows\$finder-h1.json", "$Work\rows\$finder-h2.json" }
  Run ($call + @('--play', $play, '--out', "$Work\lost-$finder.json", '--require-clean'))
}
foreach ($way in $ways) {
  if (Test-Path "$Work\causes-$way.json") { continue }
  $from = ($way -split '-')[0] -replace 'release', 'b'
  $call = @('-m', 'training.experiments.hare.loss_causes', '--work', "$Work\out\$way", '--marks', "$Work\out\$way\marks.json",
            '--players', "$Work\rows\b-h1.json", "$Work\rows\b-h2.json", '--play', $play)
  if ($from -ne 'reference') { $call += '--finds', "$Work\rows\$from-h1.json", "$Work\rows\$from-h2.json" }
  Run ($call + @('--out', "$Work\causes-$way.json", '--require-clean'))
}
if (-not (Test-Path "$Work\view.json")) {
  Run @('-m', 'training.experiments.hare.clip_view', '--work', "$Work\out\hare", '--players', "$Work\rows\b-h1.json",
        "$Work\rows\b-h2.json", '--out', "$Work\view.json", '--require-clean')
}
if (-not (Test-Path "$Work\compare.json")) {
  Run @('-m', 'training.experiments.hare.game_compare', '--game-dir', $seg, '--out-dirs', "$Work\out",
        '--reference', "$seg\autocam_detections.jsonl", '--view', "$Work\view.json",
        '--out', "$Work\compare.json", '--require-clean')
}
if ($Release) {
  if (-not (Test-Path "$Work\table.json")) {
    $seen = @('hare', 'b' | ForEach-Object { "$_=$((Get-Content "$Work\instrument-$_.json" -Raw | ConvertFrom-Json).search.pictures_a_look)" })
    Run (@('-m', 'training.experiments.hare.game_table', 'table', '--out-dirs', "$Work\out", '--film', $Film, 'release',
           '--game-json', "$seg\game.json", '--play', $play, '--out', "$Work\table.json", '--against', 'release', '--pictures') + $seen + @(
           '--require-clean', '--ways') + $ways)
  }
  if (-not (Test-Path "$Work\rows-behind-the-table")) {
    Run (@('-m', 'training.experiments.hare.game_table', 'rows', '--table', "$Work\table.json", '--out-dirs', "$Work\out",
           '--out', "$Work\rows-behind-the-table", '--require-clean', '--causes') + @($ways | ForEach-Object { "$_=$Work\causes-$_.json" }))
  }
  Run @('-m', 'training.experiments.hare.game_table', 'films', '--table', "$Work\table.json", '--out-dirs', "$Work\out",
        '--game-dir', $seg, '--out', "$Work\films", '--require-clean')
}
foreach ($f in $copied) { Remove-Item -LiteralPath $f }
Say 'DONE: every path chosen and scored; the copied recordings are deleted'
