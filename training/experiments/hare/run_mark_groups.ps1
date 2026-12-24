# Three questions about saved finds: does the keyframe cycle matter, does it matter which frame of it is
# searched, and are the losses at players? (mark_groups.py; plan and rules in EXPERIMENTS.md)
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_mark_groups.ps1 `
#       -Work <private folder> -ClipWork <work folder of run_clip_finds.ps1> -Teams <folder>,<folder>
#
# <Work>\scores holds files of field_score.py; the recordings of those games are under -Teams (a folder with
# one folder per game each), and only their indexes are read. The clips need their finds and paths in
# <ClipWork>. Runs on the processor only, from a clean Git checkout, as a job of the worker's queue
# (training/docs/FLEET.md). Refuses to start while a model is training. Safe to run again: finished parts
# are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$ClipWork,
  [Parameter(Mandatory)][string[]]$Teams,
  [string[]]$Clips = @('p01', 'p03', 'long01'),
  [int]$Cycle = 20,
  [string[]]$Starts = @('0', '8', '16', '4', '12'),
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Clips = $Clips -split ','   # a list given with -File arrives as one text
$Teams = $Teams -split ','
$Starts = $Starts -split ','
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
foreach ($t in $Teams) { if (-not (Test-Path $t)) { Stop-Run "refused: $t is not there" } }
$scores = @(Get-ChildItem "$Work\scores" -Filter *.json | Where-Object Name -ne 'total.json' | ForEach-Object FullName)
if (-not $scores) { Stop-Run "refused: no scores in $Work\scores" }
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_mark_groups.py', 'tests/test_hare_clip_path.py', 'tests/test_hare_path_score.py',
      'tests/test_decode_rotation_guard.py')

function Marks([string]$c) {
  if (Test-Path "$ClipWork\in\$c\marks.json") { "$ClipWork\in\$c\marks.json" } else { "$ClipWork\out\hare-$c-8-spares\marks.json" }
}
# 1. the marks by their place in the cycle
if (-not (Test-Path "$Work\cycle.json")) {
  $a = @('-m', 'training.experiments.hare.mark_groups', 'cycle', '--scores') + $scores + @('--teams') + $Teams
  Run ($a + @('--out', "$Work\cycle.json", '--require-clean'))
}
# 2. the marks by the nearest player, and the path's steps from player to player, for both finders
foreach ($who in 'hare', 'b') { foreach ($kind in 'players', 'holders') {
  if (Test-Path "$Work\$kind-$who.json") { continue }
  $a = @('-m', 'training.experiments.hare.mark_groups', $kind, '--work') + ($Clips | ForEach-Object { "$ClipWork\out\$who-$_-8-spares" })
  $a += @('--marks') + ($Clips | ForEach-Object { Marks $_ })
  $a += @('--finds') + ($Clips | ForEach-Object { if ($who -eq 'b') { "$ClipWork\in\$_\b.json" } else { "$ClipWork\finds\$_.json" } })
  $a += @('--players') + ($Clips | ForEach-Object { "$ClipWork\in\$_\players.json" })
  Run ($a + @('--out', "$Work\$kind-$who.json", '--require-clean'))
} }
# 3. one look a cycle, at different places in it
$a = @('-m', 'training.experiments.hare.mark_groups', 'clips', '--clips') + ($Clips | ForEach-Object { "$ClipWork\in\$_\clip.mp4" })
Run ($a + @('--spacing', "$Cycle"))
foreach ($c in $Clips) {
  $i = "$ClipWork\in\$c"
  foreach ($s in $Starts) {
    $o = "$Work\looks\$c-$s"
    if (Test-Path "$o\path.json") { Say "kept: $o"; continue }
    if (Test-Path $o) { Rename-Item $o "$c-$s.unfinished-$(Get-Date -Format HHmmss)" }
    Run @('-m', 'training.experiments.hare.clip_path', '--case', "$i\case.json", '--frame-map', "$i\map.json",
          '--field', "$i\field_polygon.json", '--players', "$i\players.json", '--finds', "$ClipWork\finds\$c.json",
          '--every', "$Cycle", '--start', "$s", '--spare-seconds', '10', '--out', $o, '--require-clean')
    Run @('-m', 'training.experiments.hare.path_score', '--work', $o, '--marks', (Marks $c), '--out', "$o\path.json",
          '--sightings', "$o\sightings.json", '--require-clean')
  }
}
Say 'DONE: all three questions measured'
