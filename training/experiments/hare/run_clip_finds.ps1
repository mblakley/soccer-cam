# Search the whole field of short clips with the hare, and choose the ball's path from the finds.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_clip_finds.ps1 `
#       -Work <private folder> -HareDir <run folder> [-Clips p01,p03] [-Every 8,16] [-SpareSeconds 10] [-HeadWeight 0.3] [-Watch 5,12]
#
# Every clip has a folder <Work>\in\<name> with clip.mp4, case.json, map.json, field_polygon.json and
# players.json, and marks.json if its marks were corrected after the case was written. Runs on the
# processor only, from a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md).
# -SpareSeconds also makes both finders' paths without balls lying still beside the field for that long
# (clip_path.drop_spares), as <Work>\out\<hare or b>-<name>-<every>-spares. Detector B's finds are
# then needed too, as <Work>\in\<name>\b.json: players.json may hold another detector's finds.
# -HeadWeight adds paths that also count finds on a player's head for less (clip_path.doubt_heads),
# as ...-heads. It needs -SpareSeconds.
# -Watch adds the hare's paths from only what a search around that many candidates would have seen
# (watch.py), as ...-watch<number>, with the other two settings as given.
# It first tries a few looks of each clip. It refuses to start while a model is training. Held-out
# games are the caller's to leave out. Safe to run again: finished clips are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$HareDir,
  [string[]]$Clips = @('p01', 'p03', 'long01', 'fresh1'),
  [string[]]$Every = @('4', '8', '16'),
  [double]$SpareSeconds = 0,
  [double]$HeadWeight = -1,
  [string[]]$Watch = @(),
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Clips = $Clips -split ','   # a list given with -File arrives as one text
$Every = $Every -split ','
$Watch = @($Watch -split ',' | Where-Object { $_ })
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
if (($HeadWeight -ge 0 -or $Watch) -and $SpareSeconds -le 0) { Stop-Run 'refused: -HeadWeight and -Watch need -SpareSeconds' }
foreach ($c in $Clips) {
  foreach ($f in 'clip.mp4', 'case.json', 'map.json', 'field_polygon.json', 'players.json') {
    if (-not (Test-Path "$Work\in\$c\$f")) { Stop-Run "refused: $Work\in\$c\$f is missing" }
  }
  if ($SpareSeconds -gt 0 -and -not (Test-Path "$Work\in\$c\b.json")) { Stop-Run "refused: $Work\in\$c\b.json is missing" }
}
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'

Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_watch.py', 'tests/test_hare_clip_path.py', 'tests/test_hare_path_score.py', 'tests/test_hare_field_score.py')

function Finds([string]$c, [string]$out, [string[]]$more) {
  if (Test-Path $out) { Say "kept: $out"; return }
  $i = "$Work\in\$c"
  Run (@('-m', 'training.experiments.hare.clip_finds', '--clip', "$i\clip.mp4", '--case', "$i\case.json",
         '--frame-map', "$i\map.json", '--run', $HareDir, '--stage', "$Work\stage", '--out', $out,
         '--every', "$($Every[0])", '--require-clean') + $more)
}
foreach ($c in $Clips) { Finds $c "$Work\trial\$c.json" @('--first', '5') }
Say 'the trial is fine; now the whole clips'
function Paths([string]$c, [string]$finds, [string]$name, [string[]]$more) {
  $i = "$Work\in\$c"
  foreach ($e in $Every) {
    $o = "$Work\out\$($name -f $e)"
    if (Test-Path "$o\path.json") { Say "kept: $o"; continue }
    if (Test-Path $o) { Rename-Item $o "$(Split-Path $o -Leaf).unfinished-$(Get-Date -Format HHmmss)" }
    Run (@('-m', 'training.experiments.hare.clip_path', '--case', "$i\case.json", '--frame-map', "$i\map.json",
           '--field', "$i\field_polygon.json", '--players', "$i\players.json", '--finds', $finds,
           '--every', "$e", '--out', $o, '--require-clean') + $more)
    $m = "$i\marks.json"
    if (-not (Test-Path $m)) { $m = "$o\marks.json" }
    Run @('-m', 'training.experiments.hare.path_score', '--work', $o, '--marks', $m, '--out', "$o\path.json",
          '--sightings', "$o\sightings.json", '--require-clean')
  }
}
foreach ($c in $Clips) {
  Finds $c "$Work\finds\$c.json" @()
  Paths $c "$Work\finds\$c.json" "hare-$c-{0}" @()
  if ($SpareSeconds -gt 0) {
    $without = @('--spare-seconds', "$SpareSeconds")
    Paths $c "$Work\finds\$c.json" "hare-$c-{0}-spares" $without
    Paths $c "$Work\in\$c\b.json" "b-$c-{0}-spares" $without
    if ($HeadWeight -ge 0) {
      $less = $without + @('--head-weight', "$HeadWeight")
      Paths $c "$Work\finds\$c.json" "hare-$c-{0}-heads" $less
      Paths $c "$Work\in\$c\b.json" "b-$c-{0}-heads" $less
      $without = $less
    }
    foreach ($k in $Watch) {
      Paths $c "$Work\finds\$c.json" "hare-$c-{0}-watch$k" ($without + @('--watch', "$k"))
    }
  }
}
Say 'DONE: every clip searched and scored'
