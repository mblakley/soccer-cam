# How fast is a look over the whole field with many crops at once, and are the finds the same? (look_speed.py; plan
# and rule in EXPERIMENTS.md)
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_look_speed.ps1 -Work <private folder> `
#       -Clip <folder with clip.mp4, case.json, map.json, field_polygon.json, players.json, b.json> -Run <trained model's folder>
#
# First the graphics chip: crops one by one, then 1, 8, 16 and 32 at once. Then three paths of the clip one after the
# other and side by side, whose files must be equal. Then the processor alone, one by one and 1, 8 and 16 at once, with
# fewer looks. No step starts after -MaxMinutes. From a clean Git checkout, as a job of the worker's queue
# (training/docs/FLEET.md). Refuses to start while a model is training. Finished parts are kept.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Clip,
  [Parameter(Mandatory)][string]$Run,
  [int]$Looks = 40,
  [int]$ProcessorLooks = 12,
  [double]$MaxMinutes = 13,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
$clock = [Diagnostics.Stopwatch]::StartNew()

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Start-Step([string[]]$a) {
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
foreach ($f in "$Run\hare.onnx", "$Clip\clip.mp4", "$Clip\case.json", "$Clip\map.json", "$Clip\field_polygon.json",
               "$Clip\players.json", "$Clip\b.json") {
  if (-not (Test-Path $f)) { Stop-Run "refused: $f is missing" }
}
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"
New-Item -ItemType Directory -Force "$Work\finds", "$Work\stage" | Out-Null
Start-Step @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_look_speed.py',
             'tests/test_hare_clip_path.py', 'tests/test_hare_field_score.py')

function Measure-Looks([string]$name, [string]$provider, [int]$looks, [int[]]$batches) {
  $files = @()
  foreach ($b in $batches) {
    $o = "$Work\finds\$name-$b.json"
    if (-not (Test-Path $o)) {
      if ($clock.Elapsed.TotalMinutes -gt $MaxMinutes) { Say "not measured, out of time: $name $b"; continue }
      $call = @('-m', 'training.experiments.hare.clip_finds', '--clip', "$Clip\clip.mp4", '--case', "$Clip\case.json",
                '--frame-map', "$Clip\map.json", '--run', $Run, '--stage', "$Work\stage", '--every', '8', '--first', "$looks",
                '--provider', $provider, '--out', $o, '--require-clean')
      if ($b) { $call += '--batch', "$b" }
      Start-Step $call
    }
    $files += $o
  }
  if ($files.Count -gt 1 -and -not (Test-Path "$Work\$name.json")) {
    Start-Step (@('-m', 'training.experiments.hare.look_speed', '--out', "$Work\$name.json", '--require-clean', '--finds') + $files)
  }
}
Measure-Looks 'graphics' 'CUDAExecutionProvider' $Looks @(0, 1, 8, 16, 32)   # 0: one by one, as until now

function Path-Call([string]$name, [string[]]$more) {
  @('-m', 'training.experiments.hare.clip_path', '--case', "$Clip\case.json", '--frame-map', "$Clip\map.json",
    '--field', "$Clip\field_polygon.json", '--players', "$Clip\players.json", '--finds', "$Clip\b.json", '--every', '8',
    '--out', "$Work\paths\$name", '--require-clean') + $more
}
if (-not (Test-Path "$Work\paths.json")) {
  if (Test-Path "$Work\paths") { Rename-Item "$Work\paths" "paths.unfinished-$(Get-Date -Format HHmmss)" }
  $kinds = [ordered]@{ plain = @(); spares = @('--spare-seconds', '10'); framed = @('--spare-seconds', '10', '--framing', 'middle22') }
  $tick = $clock.Elapsed.TotalSeconds
  foreach ($k in $kinds.Keys) { Start-Step (Path-Call "alone-$k" $kinds[$k]) }
  $alone = $clock.Elapsed.TotalSeconds - $tick
  $tick = $clock.Elapsed.TotalSeconds
  Run-Together @(foreach ($k in $kinds.Keys) { , (Path-Call "together-$k" $kinds[$k]) }) "$Work\logs"
  $together = $clock.Elapsed.TotalSeconds - $tick
  $differ = @(foreach ($k in $kinds.Keys) {
    foreach ($f in 'trajectory.json', 'clip-framer-track.json', 'clip-framer-camera-path.json', 'hare-track-evidence.json') {
      if ((Get-FileHash "$Work\paths\alone-$k\$f").Hash -ne (Get-FileHash "$Work\paths\together-$k\$f").Hash) { "$k $f" }
    }
  })
  @{ alone_seconds = $alone; together_seconds = $together; files_that_differ = $differ } | ConvertTo-Json |
    Set-Content "$Work\paths.json" -Encoding Ascii
  Get-Content "$Work\paths.json"
}
Measure-Looks 'processor' 'CPUExecutionProvider' $ProcessorLooks @(0, 16, 8, 1)
Say "DONE after $([math]::Round($clock.Elapsed.TotalMinutes, 1)) minutes"
