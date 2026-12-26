# The charge for what stays alone on the field (alone_rule.py; plan and rule in EXPERIMENTS.md), on three finished whole games.
# Nothing is searched: finds, players and marks are the saved inputs of the test cases (run_cases.ps1).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_alone_rule.ps1 -Work <private folder> -Store <store of run_cases.ps1> `
#       -Paths <out of run_chooser.ps1, with cameras> -Rows <folder with looks-game\judged.csv> -Places <places.csv of apart_answers.py> `
#       [-Seconds <n> -Cases <cases.csv> -Keepers <id,id,...>]
#
# Without -Seconds: the first game chooses the seconds (<Work>\seconds.json), and the judged places are written as test cases (<Work>\judged-cases.csv).
# With -Seconds, which must be those of clip_path.CROWD: all paths are chosen anew with run_chooser.ps1, then the kicks of each game
# (<Work>\kicks-<game>.json), the table of all test cases (<Work>\cases) and the verdict (<Work>\verdict.json).
#
# On the processor, from a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Everything it writes is private.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Store,
  [Parameter(Mandatory)][string]$Paths,
  [string]$Rows,
  [string]$Places,
  [double]$Seconds = 0,
  [string]$Cases,
  [string[]]$Keepers = @(),
  [string]$Server = '192.168.86.152',
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Keepers = @($Keepers -split ',' | Where-Object { $_ })
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Run([string]$what, [string[]]$a) {
  Say "run: $what $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $what @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force $Work | Out-Null
Run $Python @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_alone_rule.py',
      'tests/test_clip_framer.py', 'tests/test_hare_case_table.py', 'tests/test_hare_cameras_apart.py')

$held = @('--holdout', 'training/holdouts/hare.json', '--registry', "\\$Server\video\training_data\game_registry.json",
          '--holdout-sets-dir', "\\$Server\training\far_label")   # only a job of the queue can read the shares
# name in the paths = folder of the saved inputs; the first one chooses
$games = [ordered]@{ game = 'lakefront0607'; fairport0528 = 'fairport0528'; fairport0530 = 'fairport0530' }
function Get-Chooser([string]$name, [string]$crowd) {
  $in = "$Store\inputs\$($games[$name])"
  $seg = if (Test-Path "$in\segments\game.json") { "$in\segments" } else { "$in\in" }
  $rows = @(foreach ($h in 1, 2) { if ($seg -like '*segments') { "$in\rows\b-h$h.json" } else { "$seg\rows-h$h.json" } })
  $out = "$Work\caught\$name-$crowd-$(Get-Date -Format HHmmss)"
  @('--', '--game-dir', $seg, '--field', "$in\field_polygon.json", '--players') + $rows + @('--finds') + $rows +
    @('--every', '4', '--crowd', $crowd, '--ball-only', '--framing', 'wide45', '--out', $out, '--require-clean')
}

if (-not $Seconds) {
  if (-not $Rows -or -not $Places) { Stop-Run 'refused: -Rows and -Places are needed' }
  $first = @($games.Keys)[0]
  Run $Python (@('-m', 'training.experiments.hare.alone_rule', 'seconds', '--judged', "$Rows\looks-$first\judged.csv", '--work', "$Paths\$first\release-beside",
        '--out', "$Work\seconds.json", '--require-clean') + $held + (Get-Chooser $first 'metres'))
  Run $Python (@('-m', 'training.experiments.hare.cameras_apart', 'cases', '--places', $Places, '--ours', 'release-beside', '--out', "$Work\judged-cases.csv",
        '--paths') + @($games.Keys | ForEach-Object { "$_=$Paths\$_" }))
  Say 'DONE: seconds and judged cases'
  exit 0
}
if (-not $Cases -or -not $Keepers) { Stop-Run 'refused: -Cases and -Keepers are needed' }
$set = & $Python -c "from training.experiments.hare.clip_path import CROWD; print(CROWD['alone']['play_alone_s'])"
if ([double]$set -ne $Seconds) { Stop-Run "refused: clip_path chooses with $set seconds" }
$more = @($games.Keys | Where-Object { $_ -ne 'game' } | ForEach-Object { "$_;$Store\inputs\$($games[$_])" }) -join ','
Run 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$PSScriptRoot\run_chooser.ps1", '-Work', "$Work\chooser", '-GameWork', "$Store\inputs\$($games['game'])",
      '-Only', 'hare,release,release-off,release-metres,release-beside,release-alone', '-MoreGames', $more, '-Proof', 'fairport0530', '-Python', $Python)
foreach ($n in $games.Keys) {
  if (Test-Path "$Work\kicks-$n.json") { continue }
  Run $Python (@('-m', 'training.experiments.hare.alone_rule', 'kicks', '--before', "$Work\chooser\out\$n\release-beside", '--after', "$Work\chooser\out\$n\release-alone",
        '--seconds', "$Seconds", '--out', "$Work\kicks-$n.json", '--require-clean') + $held + (Get-Chooser $n 'alone'))
}
if (-not (Test-Path "$Work\cases")) {
  Run $Python (@('-m', 'training.experiments.hare.case_table', '--cases', $Cases, '--out', "$Work\cases", '--require-clean',
        '--ways', 'release', 'release-off', 'release-metres', 'release-beside', 'release-alone', '--game') + @($games.Keys | ForEach-Object {
          $in = "$Store\inputs\$($games[$_])"
          $info = if (Test-Path "$in\segments\game.json") { "$in\segments\game.json" } else { "$in\in\game.json" }
          "$_=$Work\chooser\out\$_=$info" }))
}
Run $Python (@('-m', 'training.experiments.hare.alone_rule', 'verdict', '--cases', "$Work\cases\table.csv", '--out', "$Work\verdict.json", '--require-clean', '--places') +
      $Keepers + @('--game') + @($games.Keys | ForEach-Object { "$_=$Work\chooser\table-$_.json=$Work\kicks-$_.json" }))
Say 'DONE: verdict'
