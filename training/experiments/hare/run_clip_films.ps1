# Make one-minute films of short clips from ball paths that were chosen earlier.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_clip_films.ps1 `
#       -Work <private folder of run_clip_finds.ps1> [-Clips p01,long01] [-Paths hare,b] [-Every 8] [-Spares]
#
# Each path is the folder <Work>\out\<path>-<clip>-<every> of clip_path.py; with -Spares the one ending in
# -spares, made without balls lying still beside the field. <Work>\in\<clip> holds clip.mp4
# and, if the clip has them, motion.json and stitch.json. Films go to <Work>\films. Runs on the processor
# only, from a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Refuses to
# start while a model is training. Safe to run again: finished films are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [string[]]$Clips = @('p01', 'long01'),
  [string[]]$Paths = @('hare', 'b'),
  [int]$Every = 8,
  [switch]$Spares,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Clips = $Clips -split ','   # a list given with -File arrives as one text
$Paths = $Paths -split ','
$end = if ($Spares) { '-spares' } else { '' }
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
  foreach ($p in $Paths) {
    if (-not (Test-Path "$Work\out\$p-$c-$Every$end\cpu-receipt.json")) { Stop-Run "refused: no path $p-$c-$Every$end" }
  }
}
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_clip_film.py')
foreach ($c in $Clips) {
  foreach ($p in $Paths) {
    $name = "$c-$p$end"
    $film = "$Work\films\$name.mp4"
    if (Test-Path "$Work\films\$name.json") { Say "kept: $film"; continue }
    if (Test-Path $film) { Rename-Item $film "$name.unfinished-$(Get-Date -Format HHmmss).mp4" }
    $a = @('-m', 'training.experiments.hare.clip_film', '--clip', "$Work\in\$c\clip.mp4",
           '--work', "$Work\out\$p-$c-$Every$end", '--out', $film, '--require-clean')
    foreach ($m in 'motion', 'stitch') { if (Test-Path "$Work\in\$c\$m.json") { $a += "--$m", "$Work\in\$c\$m.json" } }
    Run $a
  }
}
Say 'DONE: every film made'
