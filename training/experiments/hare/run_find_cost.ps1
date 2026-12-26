# One graded cost for every find (find_cost_fit.py; plan, signs and pass in EXPERIMENTS.md), on three finished whole games, each left out in turn.
# Nothing is searched: finds, players and marks are the saved inputs of the test cases (run_cases.ps1).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_find_cost.ps1 -Work <private folder> -Store <store of run_cases.ps1> `
#       -Rows <folder with rows-<game>\marks.csv> -LinkMs <10 or 30>
#   ... the same with -Form small|place|full -Weights <folder with <game>.json, committed> -Finished <Work\chooser of run_alone_rule.ps1> -Cases <cases.csv>
#
# Without -Form: the signs of every game at its marks (<Work>\signs), and for each form the weights for each game from the other two
# (<Work>\weights-<form>\<game>.json). They are committed before the second part runs.
# With -Form: the path of each game with its weights, the marks split by where the ball is, the table of all test cases and the verdict
# (<Work>\<form>\verdict.json). The paths of the other ways are taken from -Finished.
#
# On the processor, from a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Everything it writes is private.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Store,
  [Parameter(Mandatory)][string]$Rows,
  [double]$LinkMs = 0,
  [string]$Form,
  [string]$Weights,
  [string]$Finished,
  [string]$Cases,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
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
Run $Python @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_find_cost.py',
      'tests/test_hare_find_cost_fit.py', 'tests/test_hare_mark_finds.py', 'tests/test_clip_framer.py')

# name in the paths = folder of the saved inputs
$games = [ordered]@{ game = 'lakefront0607'; fairport0528 = 'fairport0528'; fairport0530 = 'fairport0530' }
function Get-Inputs([string]$name) {
  $in = "$Store\inputs\$($games[$name])"
  $seg = if (Test-Path "$in\segments\game.json") { "$in\segments" } else { "$in\in" }
  $finds = @(foreach ($h in 1, 2) { if (Test-Path "$in\rows\b-h$h.json") { "$in\rows\b-h$h.json" } else { "$seg\rows-h$h.json" } })
  @{ folder = $in; video = $seg; finds = $finds }
}

if (-not $Form) {
  if (-not $LinkMs) { Stop-Run 'refused: -LinkMs is needed' }
  New-Item -ItemType Directory -Force "$Work\signs" | Out-Null
  foreach ($n in $games.Keys) {
    $to = "$Work\signs\$n.json"
    if (Test-Path $to) { continue }
    $i = Get-Inputs $n
    $fps = (Get-Content "$Rows\looks-$n\outline.json" -Raw | ConvertFrom-Json).fps
    Run $Python (@('-m', 'training.experiments.hare.find_cost_fit', 'signs', '--marks', "$Rows\rows-$n\marks.csv", '--fps', "$fps", '--game', $n, '--link-m-s', "$LinkMs",
          '--holdout', 'training/holdouts/hare.json', '--out', $to, '--require-clean', '--', '--game-dir', $i.video, '--field', "$($i.folder)\field_polygon.json", '--players') +
          $i.finds + @('--finds') + $i.finds + @('--every', '4', '--crowd', 'beside', '--ball-only', '--framing', 'wide45',
          '--out', "$Work\caught\$n-$(Get-Date -Format HHmmss)", '--require-clean'))
  }
  foreach ($f in 'small', 'place', 'full') {
    New-Item -ItemType Directory -Force "$Work\weights-$f" | Out-Null
    foreach ($n in $games.Keys) {
      $to = "$Work\weights-$f\$n.json"
      if (Test-Path $to) { continue }
      Run $Python (@('-m', 'training.experiments.hare.find_cost_fit', 'fit', '--form', $f, '--out', $to, '--require-clean', '--signs') +
            @($games.Keys | Where-Object { $_ -ne $n } | ForEach-Object { "$Work\signs\$_.json" }))
    }
  }
  Say 'DONE: weights'
  exit 0
}

if (-not $Weights -or -not $Finished -or -not $Cases) { Stop-Run 'refused: -Weights, -Finished and -Cases are needed' }
foreach ($n in $games.Keys) {
  $file = "$Weights\$n.json"
  & git ls-files --error-unmatch $file 2>$null | Out-Null
  if ($LASTEXITCODE -ne 0) { Stop-Run "refused: $file is not committed" }
  if ((Get-Content $file -Raw | ConvertFrom-Json).form -ne $Form) { Stop-Run "refused: $file is of another form" }
}
$here = "$Work\$Form"
$others = 'hare', 'release', 'release-beside'
foreach ($n in $games.Keys) {
  foreach ($w in $others) {
    if (-not (Test-Path "$Finished\out\$n\$w\path.json") -or (Test-Path "$here\chooser\out\$n\$w")) { continue }
    New-Item -ItemType Directory -Force "$here\chooser\out\$n" | Out-Null
    Copy-Item "$Finished\out\$n\$w" "$here\chooser\out\$n\$w" -Recurse
  }
}
$more = @($games.Keys | Where-Object { $_ -ne 'game' } | ForEach-Object { "$_;$Store\inputs\$($games[$_])" }) -join ','
Run 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$PSScriptRoot\run_chooser.ps1", '-Work', "$here\chooser", '-GameWork', "$Store\inputs\$($games['game'])",
      '-Only', ($others + 'release-graded' -join ','), '-MoreGames', $more, '-Proof', 'fairport0530', '-Weights', $Weights, '-Python', $Python)
if (-not (Test-Path "$here\marks")) {
  Run $Python (@('-m', 'training.experiments.hare.mark_finds', '--every', '4', '--ways', 'release', 'release-beside', 'release-graded', '--of', 'release-graded',
        '--out', "$here\marks", '--game') + @($games.Keys | ForEach-Object {
          "$_=$here\chooser\rows-$_\marks.csv=$((Get-Inputs $_).finds -join ',')=$Rows\looks-$_\outline.json" }))
}
# the finished ways were chosen before the graded cost was in the program; summary.json names each commit
if (-not (Test-Path "$here\cases")) {
  Run $Python (@('-m', 'training.experiments.hare.case_table', '--cases', $Cases, '--out', "$here\cases", '--require-clean', '--mixed-code',
        '--ways', 'release', 'release-beside', 'release-graded', '--game') + @($games.Keys | ForEach-Object {
          "$($games[$_])=$here\chooser\out\$_=$((Get-Inputs $_).video)\game.json" }))
}
Run $Python (@('-m', 'training.experiments.hare.find_cost_fit', 'verdict', '--marks', "$here\marks\marks.csv", '--cases', "$here\cases\table.csv",
      '--after', 'release-graded', '--out', "$here\verdict.json", '--require-clean', '--game') + @($games.Keys | ForEach-Object { "$_=$here\chooser\table-$_.json" }))
Say 'DONE: verdict'
