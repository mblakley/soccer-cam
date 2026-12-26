# The hare follows the ball live, a small search at every frame, and Detector B's saved looks answer when the watch asks for the
# whole field (clip_finds.py --watch --whole-from): one half of a recorded game, beside the same way counted from saved finds.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_every_frame.ps1 -Work <private folder> `
#       -GameWork <folder with segments\game.json, segments\ball_labels.jsonl, field_polygon.json, rows\b-h1.json, rows\b-h2.json> `
#       -Server <GPU server> -Game '<team folder>\<game folder>' -HareDir <trained model's folder> [-Watch 1] [-Half 1] [-Trial 400] `
#       [-Counted <folder of paths>] [-Beside b,b-hare-w1a,release] [-WholeRows <hare finds of the whole field, file,file>] [-TrialOnly]
#
# First a trial of the first -Trial frames of the half, with the graphics chip and with the processor alone, for the time of a frame: with
# the crops around the candidate as in the count (around) and with one window where it was just seen (window). Then the half both ways,
# <Work>\finds\{around,window}-h<half>.json. From each the path is chosen at every 8th frame, as in the count, and at every 4th:
# <Work>\out\{around,window}{8,4}; with -WholeRows also with the looks where the path is in doubt and with followers (clip_path --ask
# --repair), {around,window}-doubt8. -Beside copies finished paths of the count from -Counted, scored on this half only. <Work>\table.json and
# <Work>\rows have all of them. The half's recordings are copied to <Work>\segments and deleted again. From a clean Git checkout, as a
# job of the worker's queue (training/docs/FLEET.md). Refuses to start while a model is training. Finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$GameWork,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Game,
  [Parameter(Mandatory)][string]$HareDir,
  [int]$Watch = 1,
  [ValidateSet(1, 2)][int]$Half = 1,
  [int]$Trial = 400,
  [switch]$TrialOnly,
  [string]$Counted,
  [string[]]$Beside = @(),
  [string[]]$WholeRows = @(),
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
$players = @("$GameWork\rows\b-h1.json", "$GameWork\rows\b-h2.json")
foreach ($f in @("$GameWork\segments\game.json", "$GameWork\segments\ball_labels.jsonl", $field, "$HareDir\hare.onnx", "$HareDir\manifest.json") + $players + $WholeRows) {
  if (-not (Test-Path $f)) { Stop-Run "refused: $f is missing" }
}
foreach ($w in $Beside) { if (-not (Test-Path "$Counted\$w\marks.json")) { Stop-Run "refused: $Counted\$w has no path" } }
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"
$seg = "$Work\segments"
New-Item -ItemType Directory -Force $seg, "$Work\finds", "$Work\stage", "$Work\out" | Out-Null
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_clip_path.py',
      'tests/test_hare_watch.py', 'tests/test_hare_field_score.py', 'tests/test_hare_path_score.py', 'tests/test_hare_game_table.py')

foreach ($f in 'game.json', 'ball_labels.jsonl') { Copy-Item "$GameWork\segments\$f" "$seg\$f" -Force }
$info = Get-Content "$seg\game.json" -Raw | ConvertFrom-Json
$offset = @{}
foreach ($s in $info.segments) { $offset[$s.seg] = $s.global_offset }
$halves = @(foreach ($p in $info.game_state) {
  if ($p.phase -match '_half$') { , @(($offset[$p.start[0]] + $p.start[1]), ($offset[$p.end[0]] + $p.end[1])) }
})
if ($halves.Count -ne 2) { Stop-Run 'refused: the game has no two halves' }
$first, $last = $halves[$Half - 1]
$play = "${first}:$last"
$margin = $HareMargin.ToString([Globalization.CultureInfo]::InvariantCulture)
$kinds = [ordered]@{ around = @(); window = @('--one-window') }
$todo = @($kinds.Keys | Where-Object { -not (Test-Path "$Work\finds\$_-h$Half.json") })
$copied = @()
if ($todo) {
  foreach ($s in $info.segments) {
    $a = $s.global_offset; $b = $a + $s.frames
    if ($first - 8 -ge $b -or $last + 8 -le $a) { continue }
    $from = Get-Item "\\$Server\video\$Game\$($s.seg).mp4"; $to = "$seg\$($s.seg).mp4"
    if (-not (Test-Path $to) -or (Get-Item $to).Length -ne $from.Length) {
      # a second copy of a segment lies beside it while the hare searches it
      if ((Get-PSDrive $Work.Substring(0, 1)).Free - 2 * $from.Length -lt $KeepFreeGB * 1GB) { Stop-Run "refused: less than $KeepFreeGB GB would stay free" }
      Copy-Item $from.FullName $to
      if ((Get-Item $to).Length -ne $from.Length) { Stop-Run "refused: $($s.seg) was not copied whole" }
    }
    $copied += $to
  }
  Say "$($copied.Count) segments are here"
}

function Follow([string]$out, [string]$kind, [string]$provider, [int]$frames) {
  if (Test-Path $out) { Say "kept: $out"; return }
  $call = @('-m', 'training.experiments.hare.clip_finds', '--game-dir', $seg, '--play', $play, '--run', $HareDir, '--stage', "$Work\stage",
            '--every', '1', '--watch', "$Watch", '--margin', $margin, '--provider', $provider, '--out', $out, '--require-clean')
  # a graphics chip works out its methods once for a full batch; the processor takes the few crops one by one
  if ($provider -ne 'CPUExecutionProvider') { $call += '--batch', "$(if ($kind -eq 'window') { 4 } else { $Batch })" }
  if ($frames) { $call += '--first', "$frames" }
  # Detector B's looks only where the count has them, so that both could ask at the same frames
  Run ($call + $kinds[$kind] + @('--whole-every', '8', '--whole-from') + $players)
}
if ($Trial -and $todo) {
  foreach ($kind in $todo) {
    Follow "$Work\finds\trial-$kind-chip.json" $kind $Provider $Trial
    Follow "$Work\finds\trial-$kind-processor.json" $kind 'CPUExecutionProvider' $Trial
  }
}
if (-not $TrialOnly) { foreach ($kind in $todo) { Follow "$Work\finds\$kind-h$Half.json" $kind $Provider 0 } }
foreach ($f in $copied) { Remove-Item -LiteralPath $f }
if ($TrialOnly) { Say 'DONE: the trial only; the copied recordings are deleted'; exit 0 }

$calls = @(); $ways = @()
foreach ($kind in $kinds.Keys) {
  foreach ($way in @("${kind}8", "${kind}4") + $(if ($WholeRows) { @("${kind}-doubt8") } else { @() })) {
    $ways += $way
    $o = "$Work\out\$way"
    if (Test-Path "$o\marks.json") { continue }   # clip_path writes it last
    if (Test-Path $o) { Rename-Item $o "$way.unfinished-$(Get-Date -Format HHmmss)" }
    $every = $way.Substring($way.Length - 1)
    # players at the same frames in both: every 32nd at the count's step
    $people = if ($every -eq '4') { 2 * $PlayersEvery } else { $PlayersEvery }
    $call = @('-m', 'training.experiments.hare.clip_path', '--game-dir', $seg, '--field', $field, '--players') + $players
    $call += @('--finds', "$Work\finds\$kind-h$Half.json", '--every', $every, '--players-every', "$people", '--crowd', $Crowd, '--framing', 'wide45',
               '--only', $play, '--out', $o, '--require-clean')
    if ($way -match '-doubt8$') { $call += @('--ask') + $players + @('--ask-run', '1', '--hare-margin', $margin, '--repair') + $WholeRows }
    $calls += , $call
  }
}
Run-Together $calls "$Work\logs\$(Get-Date -Format HHmmss)" 3   # a whole game's path takes over 2 GB
foreach ($w in $Beside) {
  $ways += $w
  if (Test-Path "$Work\out\$w") { continue }
  Copy-Item "$Counted\$w" "$Work\out\$w" -Recurse
  # the count scored the whole game; here only this half counts
  foreach ($f in 'path.json', 'sightings.json') { if (Test-Path "$Work\out\$w\$f") { Remove-Item -LiteralPath "$Work\out\$w\$f" } }
}
foreach ($w in $ways) {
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
if (-not (Test-Path "$Work\table.json")) {
  Run (@('-m', 'training.experiments.hare.game_table', 'table', '--out-dirs', "$Work\out", '--play', $play, '--against', $ways[-1],
         '--out', "$Work\table.json", '--require-clean', '--ways') + $ways)
}
if (-not (Test-Path "$Work\rows")) {
  Run (@('-m', 'training.experiments.hare.game_table', 'rows', '--table', "$Work\table.json", '--out-dirs', "$Work\out",
         '--out', "$Work\rows", '--require-clean', '--causes') + @($ways | ForEach-Object { "$_=$Work\causes-$_.json" }))
}
if (-not (Test-Path "$Work\board.json")) {
  Run (@('-m', 'training.experiments.hare.scoreboard', '--rows', "$($info.game_id)=$Work\rows", '--out', "$Work\board.json", '--ways') + $ways)
}
Say 'DONE: followed live, chosen and scored'
