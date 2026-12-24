# Show the same ball path with other framings: score the pictures, and film them under the earlier one.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_clip_framing.ps1 `
#       -Work <private folder of run_clip_finds.ps1> [-Clips p01,long01] [-Framings close28,default]
#       [-Every 8] [-SpareSeconds 10] [-HeadWeight 0.3] [-NoFilms]
#
# The framings are those of clip_path.py (FRAMINGS). Paths go to <Work>\framing\<clip>-<framing>, "default" being
# the product's own and "wide45" the one before it, scores to <Work>\framing\<clip>-view-<framings>.json, and films to <Work>\framing\films, each
# framing also below "wide45" (...-stacked.mp4). Runs on the processor only, from a clean Git
# checkout, as a job of the worker's queue (training/docs/FLEET.md). Refuses to start while a model is
# training. Safe to run again: finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [string[]]$Clips = @('p01', 'long01'),
  [string[]]$Framings = @('close28', 'default'),
  [int]$Every = 8,
  [double]$SpareSeconds = 10,
  [double]$HeadWeight = -1,
  [switch]$NoFilms,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Clips = $Clips -split ','   # a list given with -File arrives as one text
$Framings = @('wide45') + ($Framings -split ',')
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
foreach ($c in $Clips) {
  if (-not (Test-Path "$Work\finds\$c.json")) { Stop-Run "refused: no finds of $c" }
}
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_clip_view.py', 'tests/test_hare_clip_film.py', 'tests/test_hare_clip_path.py',
      'tests/test_homegrown_clip_framer.py', 'tests/test_clip_framer.py')

$to = "$Work\framing"
foreach ($c in $Clips) {
  $i = "$Work\in\$c"
  foreach ($f in $Framings) {
    $o = "$to\$c-$f"
    if (Test-Path "$o\marks.json") { Say "kept: $o"; continue }
    if (Test-Path $o) { Rename-Item $o "$c-$f.unfinished-$(Get-Date -Format HHmmss)" }
    $a = @('-m', 'training.experiments.hare.clip_path', '--case', "$i\case.json", '--frame-map', "$i\map.json",
           '--field', "$i\field_polygon.json", '--players', "$i\players.json", '--finds', "$Work\finds\$c.json",
           '--every', "$Every", '--spare-seconds', "$SpareSeconds", '--out', $o, '--require-clean')
    if ($HeadWeight -ge 0) { $a += '--head-weight', "$HeadWeight" }
    if ($f -ne 'default') { $a += '--framing', $f }
    Run $a
  }
  $view = "$to\$c-view-$($Framings -join '-').json"
  if (-not (Test-Path $view)) {
    $a = @('-m', 'training.experiments.hare.clip_view', '--work') + ($Framings | ForEach-Object { "$to\$c-$_" }) +
         @('--players', "$i\players.json", '--out', $view, '--require-clean')
    if (Test-Path "$i\marks.json") { $a += '--marks', "$i\marks.json" }
    if (Test-Path "$i\motion.json") { $a += '--motion', "$i\motion.json" }
    Run $a
  }
}
Say 'the pictures are scored'
if ($NoFilms) { Say 'DONE: no films asked for'; exit 0 }
foreach ($c in $Clips) {
  $i = "$Work\in\$c"
  foreach ($f in $Framings) {
    $film = "$to\films\$c-$f.mp4"
    if (Test-Path "$to\films\$c-$f.json") { Say "kept: $film"; continue }
    if (Test-Path $film) { Rename-Item $film "$c-$f.unfinished-$(Get-Date -Format HHmmss).mp4" }
    $a = @('-m', 'training.experiments.hare.clip_film', '--clip', "$i\clip.mp4", '--work', "$to\$c-$f",
           '--out', $film, '--require-clean')
    foreach ($m in 'motion', 'stitch') { if (Test-Path "$i\$m.json") { $a += "--$m", "$i\$m.json" } }
    if ($f -ne 'wide45') { $a += '--below', "$to\films\$c-wide45-whole.mp4" }
    Run $a
  }
}
Say 'DONE: every framing scored and filmed'
