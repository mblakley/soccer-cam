# Films six stretches of a finished whole game with the released camera above and a changed one below, a name on each half.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_showcase.ps1 -Work <new folder> `
#       -Paths <folder with one folder a way> -Table <table.json> -Rows <rows folder> -Ours release-beside `
#       -Server <address> -Game "<folder under video>" [-Stretch 16280:17304] [-Names "Today,New"]
#
# game_table.py showcase picks the stretches by a rule from the tables, before anything is drawn, and writes them to
# <Work>\places.json. The recordings they lie in are copied to <Work>\segments and deleted again. <Work>\films has a folder a
# stretch with <Ours>-stacked.mp4. Neither half has the shake or the seam corrected. From a clean Git checkout, as a job of
# the worker's queue (training/docs/FLEET.md), on the processor. The films show players: keep them out of the repository.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Paths,
  [Parameter(Mandatory)][string]$Table,
  [Parameter(Mandatory)][string]$Rows,
  [Parameter(Mandatory)][string]$Ours,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Game,
  [string]$Released = 'release',
  [string]$Stretch,
  [string]$Names = 'Today,New',
  [int]$KeepFreeGB = 60,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Start-Step([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
Say "code $(& git rev-parse HEAD)"
$source = "\\$Server\video\$Game"
if (-not (Test-Path -LiteralPath $source)) { Stop-Run "refused: $source is not there" }
$seg = "$Work\segments"
New-Item -ItemType Directory -Force $seg | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Start-Step @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_clip_film.py', 'tests/test_hare_game_table.py')
Copy-Item -LiteralPath "$source\game.json" "$seg\game.json" -Force
$common = @('--table', $Table, '--out-dirs', $Paths, '--require-clean')
if (-not (Test-Path "$Work\places.json")) {
  $a = @('-m', 'training.experiments.hare.game_table', 'showcase', '--game-json', "$seg\game.json", '--rows', $Rows, '--film', $Ours, $Released,
         '--out', "$Work\places.json") + $common
  if ($Stretch) { $a += @('--stretch', $Stretch) }
  Start-Step $a
}
$info = Get-Content "$seg\game.json" -Raw | ConvertFrom-Json
$places = (Get-Content "$Work\places.json" -Raw | ConvertFrom-Json).passages
$needed = @(foreach ($p in $places.PSObject.Properties) {
  $info.segments | Where-Object { $_.global_offset -le $p.Value[0] -and $p.Value[0] -lt $_.global_offset + $_.frames } | ForEach-Object { $_.seg }
}) | Select-Object -Unique
foreach ($s in $needed) {
  $from = Get-Item -LiteralPath "$source\$s.mp4"; $to = "$seg\$s.mp4"
  if ((Test-Path $to) -and (Get-Item $to).Length -eq $from.Length) { continue }
  if ((Get-PSDrive $Work.Substring(0, 1)).Free - $from.Length -lt $KeepFreeGB * 1GB) { Stop-Run "refused: less than $KeepFreeGB GB would stay free" }
  Copy-Item -LiteralPath $from.FullName $to
  if ((Get-Item $to).Length -ne $from.Length) { Stop-Run "refused: $s was not copied whole" }
}
Say "$(@($needed).Count) recordings are here"
$top, $bottom = $Names -split ',', 2
Start-Step (@('-m', 'training.experiments.hare.game_table', 'films', '--game-dir', $seg, '--out', "$Work\films", '--table', "$Work\places.json",
              '--out-dirs', $Paths, '--require-clean', '--names', $top, $bottom))
foreach ($s in $needed) { Remove-Item -LiteralPath "$seg\$s.mp4" }
Say 'DONE: the films are drawn; the copied recordings are deleted'
