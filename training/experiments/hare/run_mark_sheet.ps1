# Pictures of the marks briefly outside where the finder had nothing (mark_sheet.py), of open games.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_mark_sheet.ps1 -Work <private folder> `
#       -Marks <marks.csv of mark_finds.py> -Of release-beside -Server <GPU server> -Games '<name in the marks>=<team folder>\<game folder>,...'
#
# Writes <Work>\<name>\*.jpg. They show players: keep them out of the repository. The recordings are copied from the server one file at a
# time and deleted again. Runs no model. From a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md).
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Marks,
  [Parameter(Mandatory)][string]$Of,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string[]]$Games,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Games = @($Games -split ',' | Where-Object { $_ })
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Run([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Say 'refused: not a clean Git checkout'; exit 2 }
Say "code $(& git rev-parse HEAD)"
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force $Work | Out-Null
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_mark_sheet.py', 'tests/test_decode_rotation_guard.py')
# the game registry names the games as F:\..., the server's own drive letter; the held sets are found through it
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try {
  foreach ($g in $Games) {
    $name, $folder = $g -split '='
    if (Test-Path "$Work\$name") { continue }
    Run @('-m', 'training.experiments.hare.mark_sheet', '--marks', $Marks, '--called', $name, '--of', $Of, '--game-dir', "\\$Server\video\$folder",
          '--stage', "$Work\stage", '--out', "$Work\$name", '--holdout', 'training/holdouts/hare.json',
          '--registry', "\\$Server\video\training_data\game_registry.json", '--holdout-sets-dir', "\\$Server\training\far_label")
  }
} finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
Say 'DONE: the sheets are drawn'
