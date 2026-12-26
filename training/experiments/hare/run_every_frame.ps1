# The hare follows the ball live, a small search at every frame, and Detector B's saved looks answer when the watch asks for the
# whole field (clip_finds.py --watch --whole-from): a recorded game, beside the ways counted from saved finds.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_every_frame.ps1 -Work <private folder> `
#       -GameWork <folder with field_polygon.json, segments\{game.json,ball_labels.jsonl}, rows\{b-h1.json,b-h2.json}> [-Seg <folder>] [-BRows <file,file>] `
#       -Server <GPU server> -Game '<team folder>\<game folder>' -HareDir <trained model's folder> -WholeRows <hare finds of the whole field, file,file> `
#       -Counted <folder of run_two_stage.ps1 -Watch> -Beside b,release,b-hare-w1a [-Kinds window,around] [-Trial 400] [-SecondHalfMinutes 60]
#
# window: one crop where the ball should be, if it was seen at the frame before, and the crops around that place only after a miss.
# around: the crops around the place at every frame, as in the count; first half only, to see whether the count holds live.
# First a trial of -Trial frames of each, with the graphics chip and with the processor alone, for the time of a frame (-TrialOnly stops there).
# -FindsOnly stops when the search is done, for a game whose counted paths are not finished; run again without it to count.
# Then the first half, <Work>\finds\<kind>-h1.json, and window's second half if its first took less than -SecondHalfMinutes.
# From these the paths: b-hare-<kind>8 and 4 chosen at every 8th and 4th frame, b-hare-window8d also with Detector B where the path is in
# doubt and with followers (clip_path --ask --repair; the followers' finds are those of the saved whole-field search at every 8th frame).
# -Beside names finished paths of the count, scored anew. <Work>\half1 has all of them on the first half, <Work>\game window's and the
# counted ones on the whole game: rows, table.json, tiles.csv (live_tiles.py: hours from what the live run did), verdict.txt, board.json.
# The recordings are copied to <Work>\segments and deleted again. From a clean Git checkout, as a job of the worker's queue
# (training/docs/FLEET.md). Refuses to start while a model is training. Finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$GameWork,
  [string]$Seg,
  [string[]]$BRows = @(),
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Game,
  [Parameter(Mandatory)][string]$HareDir,
  [Parameter(Mandatory)][string[]]$WholeRows,
  [string]$Counted,
  [string[]]$Beside = @(),
  [string[]]$Kinds = @('window', 'around'),
  [int]$Watch = 1,
  [int]$Trial = 400,
  [switch]$TrialOnly,
  [switch]$FindsOnly,
  [double]$SecondHalfMinutes = 60,
  [double]$HareMargin = 200,
  [int]$Batch = 16,
  [string]$Crowd = 'beside',
  [int]$PlayersEvery = 4,
  [string]$Provider = 'CUDAExecutionProvider',
  [double]$KeepFreeGB = 100,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Beside = @($Beside -split ',' | Where-Object { $_ })   # a list given with -File arrives as one text
$WholeRows = @($WholeRows -split ',' | Where-Object { $_ })
$Kinds = @($Kinds -split ',' | Where-Object { $_ })
$BRows = @($BRows -split ',' | Where-Object { $_ })
if (-not $Seg) { $Seg = "$GameWork\segments" }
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
$field = "$GameWork\field_polygon.json"
$players = if ($BRows) { $BRows } else { @("$GameWork\rows\b-h1.json", "$GameWork\rows\b-h2.json") }
if ($Kinds | Where-Object { $_ -notin 'window', 'around' }) { Stop-Run 'refused: -Kinds takes window and around' }
if ($Beside -and 'b' -notin $Beside) { Stop-Run 'refused: -Beside needs b, which all are compared with' }
if ($WholeRows.Count -ne 2 -or $players.Count -ne 2) { Stop-Run 'refused: two halves of finds are needed' }
foreach ($f in @("$Seg\game.json", "$Seg\ball_labels.jsonl", $field, "$HareDir\hare.onnx", "$HareDir\manifest.json") + $players + $WholeRows) {
  if (-not (Test-Path $f)) { Stop-Run "refused: $f is missing" }
}
if (-not $TrialOnly -and -not $FindsOnly) { foreach ($w in $Beside) { if (-not (Test-Path "$Counted\out\$w\marks.json")) { Stop-Run "refused: $Counted\out\$w has no path" } } }
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"
$here = "$Work\segments"
New-Item -ItemType Directory -Force $here, "$Work\finds", "$Work\stage" | Out-Null
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_clip_path.py', 'tests/test_hare_watch.py',
      'tests/test_hare_live_tiles.py', 'tests/test_hare_droughts.py', 'tests/test_hare_field_score.py', 'tests/test_hare_path_score.py', 'tests/test_hare_game_table.py',
      'tests/test_hare_two_stage.py', 'tests/test_hare_scoreboard.py')

foreach ($f in 'game.json', 'ball_labels.jsonl') { Copy-Item "$Seg\$f" "$here\$f" -Force }
$info = Get-Content "$here\game.json" -Raw | ConvertFrom-Json
$offset = @{}
foreach ($s in $info.segments) { $offset[$s.seg] = $s.global_offset }
$halves = @(foreach ($p in $info.game_state) {
  if ($p.phase -match '_half$') { , @(($offset[$p.start[0]] + $p.start[1]), ($offset[$p.end[0]] + $p.end[1])) }
})
if ($halves.Count -ne 2) { Stop-Run 'refused: the game has no two halves' }
$plays = @($halves | ForEach-Object { "$($_[0]):$($_[1])" })
$margin = $HareMargin.ToString([Globalization.CultureInfo]::InvariantCulture)

function Copy-Half([int]$half) {
  foreach ($s in $info.segments) {
    $a = $s.global_offset; $b = $a + $s.frames
    if ($halves[$half - 1][0] - 8 -ge $b -or $halves[$half - 1][1] + 8 -le $a) { continue }
    $from = Get-Item "\\$Server\video\$Game\$($s.seg).mp4"; $to = "$here\$($s.seg).mp4"
    if (-not (Test-Path $to) -or (Get-Item $to).Length -ne $from.Length) {
      # a second copy of a segment lies beside it while the hare searches it
      if ((Get-PSDrive $Work.Substring(0, 1)).Free - 2 * $from.Length -lt $KeepFreeGB * 1GB) { Stop-Run "refused: less than $KeepFreeGB GB would stay free" }
      Copy-Item $from.FullName $to
      if ((Get-Item $to).Length -ne $from.Length) { Stop-Run "refused: $($s.seg) was not copied whole" }
    }
  }
}
function Remove-Copies {
  foreach ($s in $info.segments) { if (Test-Path "$here\$($s.seg).mp4") { Remove-Item -LiteralPath "$here\$($s.seg).mp4" } }
}
function Follow([string]$out, [string]$kind, [string]$chip, [int]$half, [int]$frames) {
  if (Test-Path $out) { Say "kept: $out"; return }
  Copy-Half $half
  $call = @('-m', 'training.experiments.hare.clip_finds', '--game-dir', $here, '--play', $plays[$half - 1], '--run', $HareDir, '--stage', "$Work\stage",
            '--every', '1', '--watch', "$Watch", '--worth-frames', '8', '--margin', $margin, '--provider', $chip, '--out', $out, '--require-clean')
  if ($kind -eq 'window') { $call += '--one-window' }
  # a graphics chip works out its methods once for a full batch; the processor takes the few crops one by one
  if ($chip -ne 'CPUExecutionProvider') { $call += '--batch', "$(if ($kind -eq 'window') { 4 } else { $Batch })" }
  if ($frames) { $call += '--first', "$frames" }
  # Detector B's looks only where the count has them, so that both could ask at the same frames
  Run ($call + @('--whole-every', '8', '--whole-from') + $players)
}
if ($Trial) {
  foreach ($kind in $Kinds) {
    Follow "$Work\finds\trial-$kind-chip.json" $kind $Provider 1 $Trial
    Follow "$Work\finds\trial-$kind-processor.json" $kind 'CPUExecutionProvider' 1 $Trial
  }
}
if ($TrialOnly) { Remove-Copies; Say 'DONE: the trial only; the copied recordings are deleted'; exit 0 }
$whole = $false
if ('window' -in $Kinds) {
  Follow "$Work\finds\window-h1.json" 'window' $Provider 1 0
  $took = (Get-Content "$Work\finds\window-h1.json" -Raw | ConvertFrom-Json).seconds / 60
  $whole = $took -lt $SecondHalfMinutes -or (Test-Path "$Work\finds\window-h2.json")
  Say "window took $([math]::Round($took, 1)) minutes for the first half; the second half $(if ($whole) { 'follows' } else { "is left out, the limit is $SecondHalfMinutes" })"
}
if ('around' -in $Kinds) { Follow "$Work\finds\around-h1.json" 'around' $Provider 1 0 }
if ($whole) { Follow "$Work\finds\window-h2.json" 'window' $Provider 2 0 }
Remove-Copies
if ($FindsOnly) { Say 'DONE: followed live, nothing chosen or scored; the copied recordings are deleted'; exit 0 }

function Count([string]$set, [string]$play, [string[]]$kinds, [int[]]$parts, [string[]]$only) {
  $into = "$Work\$set"
  New-Item -ItemType Directory -Force "$into\out" | Out-Null
  $calls = @(); $live = @(); $ways = @($Beside)
  foreach ($kind in $kinds) {
    $finds = @($parts | ForEach-Object { "$Work\finds\$kind-h$_.json" })
    foreach ($step in $(if ($kind -eq 'window') { '8', '4', '8d' } else { '8', '4' })) {
      $way = "b-hare-$kind$step"; $ways += $way; $o = "$into\out\$way"
      $live += '--way', "$way=$($finds -join ',')"
      if (Test-Path "$o\marks.json") { continue }   # clip_path writes it last
      if (Test-Path $o) { Rename-Item $o "$way.unfinished-$(Get-Date -Format HHmmss)" }
      $every = [int]$step.Substring(0, 1)
      $people = $PlayersEvery * 8 / $every   # players at the same frames in all
      $call = @('-m', 'training.experiments.hare.clip_path', '--game-dir', $here, '--field', $field, '--players') + $players + @('--finds') + $finds
      $call += @('--every', "$every", '--players-every', "$people", '--crowd', $Crowd, '--framing', 'wide45', '--out', $o, '--require-clean') + $only
      if ($step -eq '8d') { $call += @('--ask') + $players + @('--ask-run', '1', '--hare-margin', $margin, '--repair') + $WholeRows }
      $calls += , $call
    }
  }
  Run-Together $calls "$Work\logs\$set-$(Get-Date -Format HHmmss)" 3   # a whole game's path takes over 2 GB
  foreach ($w in $Beside) {
    if (Test-Path "$into\out\$w") { continue }
    Copy-Item "$Counted\out\$w" "$into\out\$w" -Recurse
    # the count scored the whole game; here only these frames count
    foreach ($f in 'path.json', 'sightings.json') { if (Test-Path "$into\out\$w\$f") { Remove-Item -LiteralPath "$into\out\$w\$f" } }
  }
  foreach ($w in $ways) {
    $o = "$into\out\$w"
    if (-not (Test-Path "$o\path.json")) {
      Run @('-m', 'training.experiments.hare.path_score', '--work', $o, '--marks', "$o\marks.json", '--play', $play,
            '--out', "$o\path.json", '--sightings', "$o\sightings.json", '--require-clean')
    }
    if (-not (Test-Path "$into\causes-$w.json")) {
      Run (@('-m', 'training.experiments.hare.loss_causes', '--work', $o, '--marks', "$o\marks.json", '--players') + $players +
        @('--finds') + $players + @('--play', $play, '--out', "$into\causes-$w.json", '--require-clean'))
    }
  }
  if (-not (Test-Path "$into\table.json")) {
    Run (@('-m', 'training.experiments.hare.game_table', 'table', '--out-dirs', "$into\out", '--play', $play, '--against', $ways[0],
           '--out', "$into\table.json", '--require-clean', '--ways') + $ways)
  }
  if (-not (Test-Path "$into\rows")) {
    Run (@('-m', 'training.experiments.hare.game_table', 'rows', '--table', "$into\table.json", '--out-dirs', "$into\out",
           '--out', "$into\rows", '--require-clean', '--causes') + @($ways | ForEach-Object { "$_=$into\causes-$_.json" }))
  }
  $call = @('-m', 'training.experiments.hare.live_tiles', '--paths', "$into\out", '--field', $field, '--hare-margin', $margin, '--out', "$into\tiles.csv")
  $told = if ($Beside) { Get-ChildItem $Counted -Recurse -Depth 1 -Filter 'tiles-all.csv' | Sort-Object LastWriteTime | Select-Object -Last 1 }
  if ($told) { $call += '--counted', $told.FullName }
  if ($told) { $call += '--watched', "$into\watched.json", '--counted-watched', "$Counted\finds\watched.json" }
  Run ($call + $live)
  foreach ($kind in $kinds) {
    $call = @('-m', 'training.experiments.hare.droughts', '--asks') + @($parts | ForEach-Object { "$Work\finds\$kind-h$_.json" })
    $call += @('--game-dir', $here, '--field', $field, '--b') + $players + @('--hare') + $WholeRows + @('--hare-margin', $margin, '--out', "$into\droughts-$kind.json")
    if ($only) { $call += '--only', $play }
    Run $call
  }
  if ($Beside) {
    Run @('-m', 'training.experiments.hare.two_stage_finds', '--verdict', "$into\rows\marks.csv", "$into\rows\stretches_off_the_ball.csv",
          '--tiles', "$into\tiles.csv", '--in-play') | Tee-Object "$into\verdict.txt"
    if ($told -and -not $only) {   # is a wrong object found out and corrected, and how long is each way apart from the strong path
      $from = @("$($info.game_id)", "$into\out\b", "$into\table.json") + $players
      $call = @('-m', 'training.experiments.hare.two_stage_finds', '--called', "$into\watched.json", '--paths', "$into\out", '--game', ($from -join '='),
                '--marks', "$into\rows\marks.csv", '--hare-margin', $margin, '--out', "$into\called.json", '--ways') + @($ways | Where-Object { $_ -ne 'release' })
      if ('release' -in $Beside -and (Get-Content "$into\out\release\cpu-receipt.json" -Raw | ConvertFrom-Json).crowd -eq 'beside') { $call += '--strong', "$into\out\release" }
      Run $call
    }
  }
  $long = @(Import-Csv "$into\tiles.csv" | Where-Object { $_.hours_every_8 } | ForEach-Object { "$($_.way)=$($_.hours_every_8)" })
  Run (@('-m', 'training.experiments.hare.scoreboard', '--rows', "$($info.game_id)=$into\rows", '--out', "$into\board.json", '--hours') + $long + @('--ways') + $ways)
  Say "counted: $into"
}
if ('around' -in $Kinds -or -not $whole) { Count 'half1' $plays[0] $Kinds @(1) @('--only', $plays[0]) }
if ($whole) { Count 'game' ($plays -join ',') @('window') @(1, 2) @() }
Say 'DONE: followed live, chosen and scored'
