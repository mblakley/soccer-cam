# Which finds and which way of choosing give the better path? Everything from saved finds, no model runs.
# (plan, expectation and rule in EXPERIMENTS.md, "The same finds with different choosers")
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_chooser.ps1 `
#       -Work <private folder> -GameWork <finished folder of run_game_test.ps1 -Release> `
#       [-ClipWork <work folder of run_clip_finds.ps1> [-Released <work folder of run_release_check.ps1 -Clips>]] [-Only <way,way>]
#
# -Released takes Detector B's finds and the players of every clip from what the released version itself saved there
# (<Released>\<clip>\detections.json, a look every 4 frames), in place of <ClipWork>\in\<clip>\{b,players}.json: some of
# these come from the search of the whole picture alone. Saved inputs that instrument_check.py finds broken stop the job.
# A way that looks more often than a finder's saved finds is left out for that clip or game, and named.
# -MoreGames name;folder[;where its marks lie][,...] adds whole games with Detector B's finds alone, for the ways that need
# no others: <folder> is that of run_game_test.ps1 -SearchOnly b (rows\b-h?.json, segments\game.json) or of
# run_game_path.ps1 (in\rows-h?.json, in\game.json). The third part is the game's own folder; its marks are copied from there.
# With release and release-off chosen, charge_rule.py says for every whole game whether the path without the charge wins
# (<Work>\charge-<game>.json), and the same for the charge in metres (charge-metres-<game>.json): -Proof names games where a tie passes, -Corner name;first:last a stretch that needs players.
# -BallOnly chooses the ball's path alone, which is the same, without working out the camera, and makes no tables (run_cases.ps1).
# Paths already in <GameWork>\out are scored as they are. Writes <Work>\out\<material>\<way>, one table for each clip
# and for the game (<Work>\table-<material>.json), and for the hare with a charge on finds beside the field the
# marks regained and lost against the hare as it is (<Work>\reports, <Work>\outside.json); the same for the release's
# (<Work>\reports-release, <Work>\outside-release.json). Runs on the processor, from a
# clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Refuses to start while a model is
# training. Safe to run again: finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$GameWork,
  [string]$ClipWork,
  [string]$Released,
  [string[]]$Clips = @('p01', 'p03', 'long01', 'fresh1'),
  [string[]]$Only = @(),
  [int]$HareEvery = 8,   # how often the hare searched the game
  [string[]]$MoreGames = @(),
  [string[]]$Proof = @(),
  [string]$Corner,
  [string]$Weights,   # <Weights>\<game>.json of find_cost_fit.py, fitted on other games, for release-graded
  [switch]$BallOnly,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Clips = @($Clips -split ',')   # a list given with -File arrives as one text
$Only = @($Only -split ',' | Where-Object { $_ })
$MoreGames = @($MoreGames -split ',' | Where-Object { $_ })
$Proof = @($Proof -split ',' | Where-Object { $_ })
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

# way = finder(s), looks every so many frames, the options. "hare", "b" and "release" are the three of
# run_game_test.ps1; "plain" chooses as the release does: no rule against balls that lie still.
$spare = @('--spare-seconds', '10')
$ways = [ordered]@{
  'hare'           = @('hare', 8, $spare)
  'b'              = @('b', 8, $spare)
  'release'        = @('b', 4, @())
  'hare-plain'     = @('hare', 8, @())
  'b-plain'        = @('b', 8, @())
  'b-plain-off'    = @('b', 8, @('--crowd', 'off'))
  'both-plain'     = @('both', 4, @())
  'both8-plain'    = @('both', 8, @())
  'hare-out1'      = @('hare', 8, ($spare + @('--outside-weight', '0.37')))
  'hare-out2'      = @('hare', 8, ($spare + @('--outside-weight', '0.135')))
  'both8-out1'     = @('both', 8, ($spare + @('--outside-weight', '0.37')))
  'release-closer' = @('b', 4, @())
  # no charge for being far from the players, and one for lying beside the field in its place
  'hare-off'       = @('hare', 8, ($spare + @('--crowd', 'off')))
  'hare-off-out1'  = @('hare', 8, ($spare + @('--crowd', 'off', '--outside-weight', '0.37')))
  'hare-off-out2'  = @('hare', 8, ($spare + @('--crowd', 'off', '--outside-weight', '0.135')))
  'release-off'    = @('b', 4, @('--crowd', 'off'))
  'release-metres' = @('b', 4, @('--crowd', 'metres'))
  'release-beside' = @('b', 4, @('--crowd', 'beside'))
  'release-alone'  = @('b', 4, @('--crowd', 'alone'))
  # one graded cost for every find in place of the charge
  'release-graded' = @('b', 4, @('--find-weights', '<game>'))
  'release-off-out1' = @('b', 4, @('--crowd', 'off', '--outside-weight', '0.37'))
  'hare-every4'    = @('hare', 4, $spare)
  # Detector B's finds near the camera, the hare's beyond: the most that B scoring the hare's near finds could give
  'both8-near-far' = @('both', 8, ($spare + @('--near-far')))
  # no charge for being far from the players: a passage beside the field of over 16 s is struck, the path chosen again
  'release-strike' = @('b', 4, @('--crowd', 'off', '--strike-outside', '16'))
  'hare-strike'    = @('hare', 8, ($spare + @('--crowd', 'off', '--strike-outside', '16')))
  # a new start costs a fixed sum, everything else is charged by the look; these keep the balance of every 4 frames
  'hare-timed'     = @('hare', 8, ($spare + @('--restart-by-time')))
  'b-timed'        = @('b', 8, ($spare + @('--restart-by-time')))
  'b-plain-timed'  = @('b', 8, @('--restart-by-time'))
  # players looked for at every 32nd frame only
  'hare-players4'    = @('hare', 8, ($spare + @('--players-every', '4')))
  'release-players8' = @('b', 4, @('--players-every', '8'))
  'both8-off-out1' = @('both', 8, ($spare + @('--crowd', 'off', '--outside-weight', '0.37')))
}
foreach ($o in $Only) { if (-not $ways.Contains($o)) { Stop-Run "refused: no way is called $o" } }
$names = @($ways.Keys | Where-Object { -not $Only -or $_ -in $Only })
if (-not $BallOnly -and 'hare' -notin $names) { Stop-Run 'refused: every way is compared with hare' }

if ('release-graded' -in $names -and -not $Weights) { Stop-Run 'refused: release-graded needs -Weights' }
$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD); ways: $($names -join ', ')"
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'hare\.train ' }) {
  Stop-Run 'refused: a model is training on this machine'
}
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force $Work | Out-Null   # pytest makes its folder but not the one above
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_clip_path.py',
      'tests/test_hare_lost_ball.py', 'tests/test_hare_game_table.py', 'tests/test_hare_path_score.py',
      'tests/test_clip_framer.py', 'tests/test_homegrown_clip_framer.py', 'tests/test_hare_instrument_check.py',
      'tests/test_hare_charge_rule.py')

# every way for one clip or game, side by side in threes, then scores and one table
function Measure-Ways([string]$name, [string[]]$video, [string[]]$players, [hashtable]$finds, [string]$marks, [string]$play, [hashtable]$step) {
  $here = "$Work\out\$name"
  $all = $names
  $names = @($all | Where-Object {
    $need = @(if ($ways[$_][0] -eq 'both') { 'b', 'hare' } else { $ways[$_][0] })
    -not ($need | Where-Object { -not $finds[$_] }) -and $ways[$_][1] % $step[$need[0]] -eq 0 })
  $not = @($all | Where-Object { $_ -notin $names })
  if ($not) { Say "$name is searched too rarely, or not at all, for: $($not -join ', ')" }
  if (-not $names) { Stop-Run "refused: nothing to choose for $name" }
  foreach ($f in @($names | ForEach-Object { if ($ways[$_][0] -eq 'both') { 'hare', 'b' } else { $ways[$_][0] } } | Sort-Object -Unique)) {
    Run (@('-m', 'training.experiments.hare.instrument_check', 'check') + $video + @('--players') + $players + @('--finds') + $finds[$f] +
      @('--every', "$($step[$f])", '--out', "$Work\instrument-$name-$f.json", '--require-clean'))   # refuses a broken search
  }
  $calls = @()
  foreach ($w in $names) {
    $o = "$here\$w"
    if (Test-Path "$o\marks.json") { continue }   # clip_path writes it last
    if (Test-Path $o) { Rename-Item $o "$w.unfinished-$(Get-Date -Format HHmmss)" }
    $finder, $every, $more = $ways[$w]
    $more = @($more | ForEach-Object { if ($_ -eq '<game>') { "$Weights\$name.json" } else { $_ } })
    $from = if ($finder -eq 'both') { @('--finds') + $finds['b'] + @('--also') + $finds['hare'] } else { @('--finds') + $finds[$finder] }
    $view = if ($w -like 'release*' -and $w -ne 'release-closer') { 'wide45' } else { 'middle22' }
    $calls += , (@('-m', 'training.experiments.hare.clip_path') + $video + @('--players') + $players + $from +
      @('--every', "$every") + $more + $(if ($BallOnly) { @('--ball-only') } else { @() }) + @('--framing', $view, '--out', $o, '--require-clean'))
  }
  for ($i = 0; $i -lt $calls.Count; $i += 3) {   # a whole game's path takes over 2 GB
    Run-Together @($calls[$i..([math]::Min($i + 2, $calls.Count - 1))]) "$Work\logs\$name-$i"
  }
  foreach ($w in $names) {
    $o = "$here\$w"
    # the clips of old have their marks in a file of their own
    if ($marks -and (Get-FileHash $marks).Hash -ne (Get-FileHash "$o\marks.json").Hash) { Copy-Item $marks "$o\marks.json" -Force }
    if (Test-Path "$o\path.json") { continue }
    Run @('-m', 'training.experiments.hare.path_score', '--work', $o, '--marks', "$o\marks.json", '--play', $play,
          '--out', "$o\path.json", '--sightings', "$o\sightings.json", '--require-clean')
  }
  if ($BallOnly) { return }   # the tables also say what is in the picture
  if (-not (Test-Path "$Work\table-$name.json")) {
    $base = if ('release' -in $names) { 'release' } else { $names[0] }
    $seen = @(foreach ($f in 'hare', 'b') {   # pictures at a look, where the saved search says it
      $file = "$Work\instrument-$name-$f.json"
      $each = if (Test-Path $file) { (Get-Content $file -Raw | ConvertFrom-Json).search.pictures_a_look }
      if ($each) { "$f=$each" }
    })
    if ($seen) { $seen = @('--pictures') + $seen }
    Run (@('-m', 'training.experiments.hare.game_table', 'table', '--out-dirs', $here, '--play', $play, '--against', $base) + $seen + @(
           '--out', "$Work\table-$name.json", '--require-clean', '--ways') + $names)
  }
  if (-not (Test-Path "$Work\rows-$name")) {
    Run @('-m', 'training.experiments.hare.game_table', 'rows', '--table', "$Work\table-$name.json", '--out-dirs', $here,
          '--out', "$Work\rows-$name", '--require-clean')
  }
  foreach ($base in 'hare', 'release') {
    $out = @($names | Where-Object { $_ -like "$base-o*" })
    $to = if ($base -eq 'hare') { "$Work\reports\$name.json" } else { "$Work\reports-release\$name.json" }
    if ($out -and $base -in $names -and -not (Test-Path $to)) {
      Run (@('-m', 'training.experiments.hare.lost_ball', 'one', '--work', "$here\$base") + @($out | ForEach-Object { "$here\$_" }) +
        @('--marks', "$here\$base\marks.json", '--players') + $players + @('--finds') + $finds[$ways[$base][0]] +
        @('--play', $play, '--out', $to, '--require-clean'))
    }
  }
}

function Get-Play($info) {
  $offset = @{}
  foreach ($s in $info.segments) { $offset[$s.seg] = $s.global_offset }
  $halves = @(foreach ($p in $info.game_state) {
    if ($p.phase -match '_half$') { "$($offset[$p.start[0]] + $p.start[1]):$($offset[$p.end[0]] + $p.end[1])" }
  })
  if ($halves.Count -ne 2) { Stop-Run 'refused: the game has no two halves' }
  $halves -join ','
}

# the rule for dropping the charge far from the players (charge_rule.py)
function Test-Charge([string]$name, [string[]]$players) {
  if ($BallOnly) { return }
  foreach ($w in 'release-off', 'release-metres', 'release-beside', 'release-alone') {
    $to = if ($w -eq 'release-off') { "$Work\charge-$name.json" } else { "$Work\charge-$($w.Substring(8))-$name.json" }
    if ('release' -notin $names -or $w -notin $names -or (Test-Path $to)) { continue }
    $a = @('-m', 'training.experiments.hare.charge_rule', '--table', "$Work\table-$name.json", '--out-dirs', "$Work\out\$name",
           '--way', $w, '--players') + $players
    if ($name -in $Proof) { $a += '--tie-passes' }
    if ($Corner -and ($Corner -split ';')[0] -eq $name) { $a += '--stretch', ($Corner -split ';')[1] }
    Run ($a + @('--out', $to, '--require-clean'))
  }
}

if ($ClipWork) {
  foreach ($c in $Clips) {
    $i = "$ClipWork\in\$c"
    $marks = if (Test-Path "$i\marks.json") { "$i\marks.json" } else { '' }
    $n = (Get-Content "$i\map.json" -Raw | ConvertFrom-Json).frames.Count
    $bFile = "$i\b.json"; $players = "$i\players.json"
    if ($Released) { $bFile = $players = "$Released\$c\detections.json" }   # the check compares the recordings
    # two clips have Detector B's finds on every 8th frame only
    $b = Get-Content $bFile -Raw | ConvertFrom-Json
    $looks = @(if ($b.samples) { $b.samples | ForEach-Object { $_.native_frame } } else { $b.frames.PSObject.Properties.Name | ForEach-Object { [int]$_ } })
    if ($looks.Count -lt 2) { Stop-Run "refused: cannot tell how often $bFile looks" }
    Measure-Ways $c @('--case', "$i\case.json", '--frame-map', "$i\map.json", '--field', "$i\field_polygon.json") `
      @($players) @{ hare = @("$ClipWork\finds\$c.json"); b = @($bFile) } $marks "0:$n" @{ hare = 4; b = $looks[1] - $looks[0] }
  }
}
$seg = "$GameWork\segments"
$info = Get-Content "$seg\game.json" -Raw | ConvertFrom-Json
$play = Get-Play $info
New-Item -ItemType Directory -Force "$Work\out\game" | Out-Null
foreach ($w in $names) {
  if ((Test-Path "$GameWork\out\$w\path.json") -and -not (Test-Path "$Work\out\game\$w")) {
    Copy-Item "$GameWork\out\$w" "$Work\out\game\$w" -Recurse
  }
}
$rows = @("$GameWork\rows\b-h1.json", "$GameWork\rows\b-h2.json")
Measure-Ways 'game' @('--game-dir', $seg, '--field', "$GameWork\field_polygon.json") $rows `
  @{ hare = @("$GameWork\rows\hare-h1.json", "$GameWork\rows\hare-h2.json"); b = $rows } '' $play @{ hare = $HareEvery; b = 4 }
Test-Charge 'game' $rows
foreach ($g in $MoreGames) {
  $name, $folder, $from = $g -split ';'
  $in = if (Test-Path "$folder\segments\game.json") { "$folder\segments" } else { "$folder\in" }
  $rows = @(foreach ($h in 1, 2) { if ($in -like '*segments') { "$folder\rows\b-h$h.json" } else { "$in\rows-h$h.json" } })
  foreach ($f in $rows + "$in\game.json") { if (-not (Test-Path -LiteralPath $f)) { Stop-Run "refused: $f is missing" } }
  if ($from) { Copy-Item -LiteralPath "$from\ball_labels.jsonl" "$in\ball_labels.jsonl" -Force }
  $info = Get-Content "$in\game.json" -Raw | ConvertFrom-Json
  New-Item -ItemType Directory -Force "$Work\fields" | Out-Null
  [IO.File]::WriteAllText("$Work\fields\$name.json", (@{ polygon = $info.field_polygon } | ConvertTo-Json -Compress -Depth 5))
  Measure-Ways $name @('--game-dir', $in, '--field', "$Work\fields\$name.json") $rows @{ b = $rows } '' (Get-Play $info) @{ b = 4 }
  Test-Charge $name $rows
}
foreach ($part in '', '-release') {
  $reports = @(Get-ChildItem "$Work\reports$part" -Filter *.json -ErrorAction SilentlyContinue | ForEach-Object FullName)
  if ($reports -and -not (Test-Path "$Work\outside$part.json")) {
    Run (@('-m', 'training.experiments.hare.lost_ball', 'total', '--reports') + $reports + @('--out', "$Work\outside$part.json", '--require-clean'))
  }
}
Say 'DONE: every way chosen and scored'
