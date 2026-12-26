# The hare looks at the whole field, Detector B only at the tiles with the hare's best finds: how much worse does the
# release's chooser follow? Counted from saved finds, no model runs. (rule in two_stage_finds.py and EXPERIMENTS.md)
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_two_stage.ps1 `
#       -Work <private folder> -GameWork <finished folder of run_game_test.ps1 -Release> [-HareRows <file,file>] `
#       [-Still | -Mixed -Watch] [-Crowd off] [-PlayersEvery 4] [-Only <way,way>] [-ReleaseOut <folder of the released version's path>]
#
# -HareRows takes another hare's finds of the same game. -Seg and -BRows are for a game whose game.json with its marks, and whose finds of
# Detector B with the players, lie elsewhere than in <GameWork>\segments and <GameWork>\rows. One more path, b-players4, has Detector B on every tile and
# players at every 4th look only. Writes <Work>\finds (one file a way, tiles.csv), <Work>\out\<way>, <Work>\table.json,
# <Work>\rows (marks.csv, stretches_off_the_ball.csv and others), <Work>\at-marks and <Work>\verdict.txt. Runs on the
# processor, from a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Refuses to start while
# a model is training. Safe to run again: finished parts are kept.
# -Mixed counts the ways that hand the hare's own finds to the chooser too, for a PC without a strong graphics chip, and judges the marks in play.
# -Watch counts the ways in which the hare searches only around a few candidates and Detector B looks at the whole field when the watch
# asks (two_stage_finds.py), judges the marks in play, writes the scoreboard (<Work>\board.json) and says whether Detector B's look came
# when a wrong object was followed (<Work>\called.json); with -Rests <csv> -RestsGame <the game's name there> also where a path rested.
# The ways named d ask Detector B after the path is chosen, where the path is in doubt, and choose it again (clip_path --ask);
# those named d3 ask at three looks side by side for each doubt. e and e3 follow one candidate forwards and once more backwards. In all four
# every find of a look over the whole field that the path does not go through starts a follower both ways (clip_path --repair).
# b-hare-mix0p has Detector B see one tile on the finished path and chooses it again (clip_path --check), and so has b-hare-mix0v, where it only
# says yes or no there (--check-keeps-scores).
# -Mixed and -Watch go together: one table of all ways for an ordinary PC. -PlayersEvery is the step at which these ways look for
# players; Detector B on every tile, b-hare-near and b-hare-both keep players at every look. -Only counts some of the ways, and always b.
# With slashes, -Only a,b/c,d counts them in rounds: after each one all tables of the ways chosen so far are in <Work>\round-<n>.
# -Still counts the ways whose standing finds take no place, for the best 3 and 6, and judges the marks in play. -Crowd is
# how the chooser charges finds far from the players (clip_path.CROWD), for every path. -ReleaseOut is for a game that was
# only searched (run_game_test.ps1 -SearchOnly) and whose released path run_chooser.ps1 chose. With -Watch, a path there that was chosen with the
# charge beside the field is the strong PC's path: called.json then also says how long each way is apart from it (strong_path.py).
# -HareMargin: the hare's finds count up to so many px beyond the outline. Finds of a wider search are narrowed first (narrow_finds.py,
# <Work>\hare); a wider count than the search is refused. -BallPx 10 for a hare whose crops are sized to the ball (sized10). -CropS is the
# seconds one of its crops takes, for the hours; without it the measured time of the plain hare counts.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$GameWork,
  [string]$Seg,
  [string[]]$BRows = @(),
  [string[]]$HareRows = @(),
  [switch]$Still,
  [switch]$Mixed,
  [switch]$Watch,
  [string]$Crowd = 'degrees',
  [string]$ReleaseOut,
  [int]$PlayersEvery = 1,
  [string[]]$Only = @(),
  [string]$Rests,
  [string]$RestsGame,
  [double]$HareMargin = 100,
  [double]$BallPx = 0,
  [double]$CropS = 0,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$HareRows = @($HareRows -split ',' | Where-Object { $_ })   # a list given with -File arrives as one text
$BRows = @($BRows -split ',' | Where-Object { $_ })
$rounds = @(($Only -join ',') -split '/' | ForEach-Object { , @($_ -split ',' | Where-Object { $_ }) })
$Only = @($rounds | ForEach-Object { $_ })
if (-not $ReleaseOut) { $ReleaseOut = "$GameWork\out\release" }
if (-not $HareRows) { $HareRows = @("$GameWork\rows\hare-h1.json", "$GameWork\rows\hare-h2.json") }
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
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
if (-not $Seg) { $Seg = "$GameWork\segments" }
$field = "$GameWork\field_polygon.json"
$players = if ($BRows) { $BRows } else { @("$GameWork\rows\b-h1.json", "$GameWork\rows\b-h2.json") }
foreach ($f in @("$seg\game.json", "$seg\ball_labels.jsonl", $field, "$ReleaseOut\path.json") + $players + $HareRows) {
  if (-not (Test-Path $f)) { Stop-Run "refused: $f is missing" }
}
New-Item -ItemType Directory -Force "$Work\out" | Out-Null
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_two_stage.py', 'tests/test_hare_narrow_finds.py', 'tests/test_hare_watch.py', 'tests/test_hare_scoreboard.py', 'tests/test_hare_strong_path.py', 'tests/test_hare_droughts.py',
      'tests/test_hare_clip_path.py', 'tests/test_hare_game_table.py', 'tests/test_hare_path_score.py',
      'tests/test_hare_loss_causes.py', 'tests/test_hare_instrument_check.py', 'tests/test_clip_framer.py')

$margin = $HareMargin.ToString([Globalization.CultureInfo]::InvariantCulture)
$sized = if ($BallPx) { @('--ball-px', $BallPx.ToString([Globalization.CultureInfo]::InvariantCulture)) } else { @() }
if (-not (Test-Path "$Work\hare")) {
  Run (@('-m', 'training.experiments.hare.narrow_finds', '--field', $field, '--margin', $margin, '--out', "$Work\hare") + $sized + @('--finds') + $HareRows)
}
$HareRows = @($HareRows | ForEach-Object { "$Work\hare\$(Split-Path $_ -Leaf)" })
$perCrop = if ($CropS) { @('--crop-s', $CropS.ToString([Globalization.CultureInfo]::InvariantCulture)) } else { @() }
# a broken search is refused here, before a path is chosen from it
foreach ($finder in 'hare', 'b') {
  $finds, $every = if ($finder -eq 'hare') { $HareRows, 8 } else { $players, 4 }
  Run (@('-m', 'training.experiments.hare.instrument_check', 'check', '--game-dir', $seg, '--field', $field, '--players') + $players +
    @('--finds') + $finds + @('--every', "$every", '--out', "$Work\instrument-$finder.json", '--require-clean'))
}
$info = Get-Content "$seg\game.json" -Raw | ConvertFrom-Json
$offset = @{}
foreach ($s in $info.segments) { $offset[$s.seg] = $s.global_offset }
$play = @(foreach ($p in $info.game_state) {
  if ($p.phase -match '_half$') { "$($offset[$p.start[0]] + $p.start[1]):$($offset[$p.end[0]] + $p.end[1])" }
}) -join ','
$count = @('-m', 'training.experiments.hare.two_stage_finds', '--b') + $players + @('--hare') + $HareRows + @('--field', $field, '--every', '8', '--hare-margin', $margin) + $sized
if ($Still -or $Watch) {
  $fps = ($info.segments | ForEach-Object { [double]$_.fps } | Measure-Object -Average).Average
  $count += if ($Still) { '--still', '--top', '3', '6' } else { '--watch' }
  $count += '--fps', $fps.ToString([Globalization.CultureInfo]::InvariantCulture)
}
if ($Mixed) { $count += '--mixed' }
if (-not (Test-Path "$Work\finds\tiles.csv")) { Run ($count + @('--out', "$Work\finds")) }
elseif ($Watch -and @('b-hare-f', 'b-follow-g' | Where-Object { $_ -in $Only -and $_ -notin @((Import-Csv "$Work\finds\tiles.csv").way) })) {
  # a folder counted before these ways existed: written anew, and the paths there stay only if their finds are the same
  if (Test-Path "$Work\finds-new") { Remove-Item "$Work\finds-new" -Recurse }
  Run ($count + @('--out', "$Work\finds-new"))
  foreach ($f in Get-ChildItem "$Work\finds" -Filter 'b*.json') {
    if ((Get-FileHash $f.FullName).Hash -ne (Get-FileHash "$Work\finds-new\$($f.Name)").Hash) { Stop-Run "refused: $($f.Name) is not the same any more; count into a new folder" }
  }
  Rename-Item "$Work\finds" "finds-before-$(Get-Date -Format HHmmss)"
  Rename-Item "$Work\finds-new" 'finds'
}
foreach ($w in @('b-hare-f', 'b-follow-g' | Where-Object { $Watch -and $_ -in $Only -and -not (Test-Path "$Work\droughts-$_.json") })) {
  Run (@('-m', 'training.experiments.hare.droughts', '--asks', "$Work\finds\watched.json", '--way', $w, '--answer', '0.2', '--game-dir', $seg, '--field', $field,
         '--b') + $players + @('--hare') + $HareRows + @('--hare-margin', $margin, '--out', "$Work\droughts-$w.json"))
}
if ($Watch -and -not $BallPx -and -not (Test-Path "$Work\droughts-b-hare-w1a.json")) {   # how long it goes on asking for the whole field
  Run (@('-m', 'training.experiments.hare.droughts', '--asks', "$Work\finds\watched.json", '--way', 'b-hare-w1a', '--game-dir', $seg, '--field', $field,
         '--b') + $players + @('--hare') + $HareRows + @('--hare-margin', $margin, '--out', "$Work\droughts-b-hare-w1a.json"))
}
$tiles = Import-Csv "$Work\finds\tiles.csv"
$ways = @($tiles.way)
$base = @{}   # a way that asks where its path is in doubt, and the finds it starts from
if ($Watch) {
  foreach ($w in $ways) { if ($w -match '^b-hare-w\d+a$') { foreach ($s in 'd', 'd3') { $base[$w -replace 'a$', $s] = $w } } }
  foreach ($s in 'd', 'd3') { $base["b-hare-mix0$s"] = 'b-hare-mix0' }
  foreach ($s in 'p', 'v') { $base["b-hare-mix0$s"] = 'b-hare-mix0' }
  $ways += @($base.Keys | Sort-Object)
}
foreach ($w in $Only) { if ($w -notin $ways) { Stop-Run "refused: there is no way $w" } }
$every_way = $ways
for ($round = 1; $round -le $rounds.Count; $round++) {
  $into = if ($rounds.Count -gt 1) { "$Work\round-$round" } else { $Work }
  if ($rounds.Count -gt 1 -and (Test-Path "$into\board.json")) { Say "kept: round $round"; continue }
  New-Item -ItemType Directory -Force $into | Out-Null
  $Only = @($rounds[0..($round - 1)] | ForEach-Object { $_ })
  $ways = $every_way
  if ($Only) {
    $needed = @($Only) + 'b' + @($Only | Where-Object { $_ -match '^b-hare-w\d+(b|c|d3?|e3?)$' } | ForEach-Object { $_ -replace '[bcde]3?$', 'a' })
    if ($Only -match '^b-(hare-f|follow-g)$') { $needed += 'b-hare-w1a' }
    if ($Only -match '^b-hare-mix(0d3?|0[pv]|[123])$') { $needed += 'b-hare-mix0' }   # what the further looks corrected is told against these
    $ways = @($ways | Where-Object { $_ -in $needed })
  }
  if (-not $Still -and -not $Mixed -and -not $Watch) { $ways += 'b-players4' }
  $calls = @()
  # those that ask after the game choose their path several times: they start first
  foreach ($w in @($ways | Where-Object { $_ -match '([de]3?|0[pv])$' }) + @($ways | Where-Object { $_ -notmatch '([de]3?|0[pv])$' })) {
    $o = "$Work\out\$w"
    if (Test-Path "$o\marks.json") { continue }   # clip_path writes it last
    if (Test-Path $o) { Rename-Item $o "$w.unfinished-$(Get-Date -Format HHmmss)" }
    $call = @('-m', 'training.experiments.hare.clip_path', '--game-dir', $seg, '--field', $field, '--players') + $players
    $call += if ($w -eq 'b-players4') { @('--finds', "$Work\finds\b.json", '--players-every', '4') }
      elseif ($w -eq 'b-hare-mix0p') { @('--finds', "$Work\finds\b-hare-mix0.json", '--check', "$Work\finds\b.json") }
      elseif ($w -eq 'b-hare-mix0v') { @('--finds') + $HareRows + @('--check', "$Work\finds\b.json", '--check-keeps-scores') }
      elseif ($base[$w]) { @('--finds', "$Work\finds\$($base[$w]).json", '--ask', "$Work\finds\b.json", '--ask-run', $(if ($w -match 'd3$') { '3' } else { '1' })) }
      else { @('--finds', "$Work\finds\$w.json") }
    if ($w -match '^b-hare-w\d+[de]3?$') { $call += @('--hare-margin', $margin) + $sized + @('--repair') + $HareRows }
    if ($w -match '^b-hare-(mix|crops|w)\d|^b-hare-f$|^b-follow-g$') { $call += '--players-every', "$PlayersEvery" }
    $calls += , ($call + @('--every', '8', '--crowd', $Crowd, '--framing', 'wide45', '--out', $o, '--require-clean'))
  }
  Run-Together $calls "$Work\logs\$round-$(Get-Date -Format HHmmss)" 3   # a whole game's path takes over 2 GB
  $tileFile = "$Work\finds\tiles.csv"
  if ($Watch) {   # what the paths asked for is known now
    $tileFile = "$into\tiles-all.csv"
    Run (@('-m', 'training.experiments.hare.two_stage_finds', '--passes', "$Work\finds\tiles.csv", '--paths', "$Work\out", '--field', $field, '--hare-margin', $margin, '--out', $tileFile) + $sized + $perCrop + @('--ways') + $ways)
    $tiles = Import-Csv $tileFile
  }
  if (-not (Test-Path "$Work\out\release")) { Copy-Item $ReleaseOut "$Work\out\release" -Recurse }
  foreach ($w in @($ways) + 'release') {
    $o = "$Work\out\$w"
    if (-not (Test-Path "$o\path.json")) {
      Run @('-m', 'training.experiments.hare.path_score', '--work', $o, '--marks', "$o\marks.json", '--play', $play,
            '--out', "$o\path.json", '--sightings', "$o\sightings.json", '--require-clean')
    }
    if (-not (Test-Path "$Work\causes-$w.json")) {
      Run (@('-m', 'training.experiments.hare.loss_causes', '--work', $o, '--marks', "$o\marks.json", '--players') + $players +
        @('--finds') + $players + @('--play', $play, '--out', "$Work\causes-$w.json", '--require-clean'))
    }
  }
  $ways += 'release'
  if (-not (Test-Path "$into\table.json")) {
    $crops = (Get-Content "$Work\instrument-hare.json" -Raw | ConvertFrom-Json).search.pictures_a_look
    $seen = @("hare=$crops") + @($tiles | ForEach-Object { "$($_.way)=$($_.tiles_mean)" })
    Run (@('-m', 'training.experiments.hare.game_table', 'table', '--out-dirs', "$Work\out", '--play', $play, '--against', 'b',
           '--out', "$into\table.json", '--require-clean', '--pictures') + $seen + @('--ways') + $ways)
  }
  if (-not (Test-Path "$into\rows")) {
    Run (@('-m', 'training.experiments.hare.game_table', 'rows', '--table', "$into\table.json", '--out-dirs', "$Work\out",
           '--out', "$into\rows", '--require-clean', '--causes') + @($ways | ForEach-Object { "$_=$Work\causes-$_.json" }))
  }
  if (-not (Test-Path "$Work\at-marks\at_marks.csv")) { Run ($count + @('--marks', "$into\rows\marks.csv", '--out', "$Work\at-marks")) }
  if ($Watch -and 'b-hare-mix0' -in $ways -and -not (Test-Path "$into\ceiling.json")) {   # the most mix1 to mix3 and a repair of mix0 can reach
    Run (@('-m', 'training.experiments.hare.two_stage_finds', '--b') + $players + @('--hare') + $HareRows + @('--field', $field, '--every', '8',
           '--ceiling', "$into\rows\marks.csv", '--out', "$into\ceiling.json"))
  }
  # b-players4 stands in no tiles.csv, so of its line only the first three points count
  $judge = @('-m', 'training.experiments.hare.two_stage_finds', '--verdict', "$into\rows\marks.csv",
             "$into\rows\stretches_off_the_ball.csv", '--tiles', $tileFile)
  if ($Still -or $Mixed -or $Watch) { $judge += '--in-play' }
  Run $judge | Tee-Object "$into\verdict.txt"
  if ($Watch) {
    $from = @("$($info.game_id)", "$Work\out\b", "$into\table.json") + $players
    $call = @('-m', 'training.experiments.hare.two_stage_finds', '--called', "$Work\finds\watched.json", '--paths', "$Work\out",
              '--game', ($from -join '='), '--marks', "$into\rows\marks.csv", '--hare-margin', $margin, '--out', "$into\called.json") + $sized + $perCrop + @('--ways') + @($ways | Where-Object { $_ -ne 'release' })
    if ($Rests) { $call += '--rests', $Rests, '--rests-game', $RestsGame }
    if ((Get-Content "$Work\out\release\cpu-receipt.json" -Raw | ConvertFrom-Json).crowd -eq 'beside') { $call += '--strong', "$Work\out\release" }
    Run $call
    if (-not (Test-Path "$into\board.json")) {
      $long = @($tiles | ForEach-Object { "$($_.way)=$($_.hours_every_8)" })
      Run (@('-m', 'training.experiments.hare.scoreboard', '--rows', "$($info.game_id)=$into\rows", '--out', "$into\board.json", '--hours') + $long + @('--ways') + $ways)
    }
  }
  Say "round $round of $($rounds.Count) is counted: $into"
}
Say 'DONE: every way chosen, scored and judged'
