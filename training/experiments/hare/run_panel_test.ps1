# Counts and draws the moments of the panel test (panel_test.py): which spot is the ball, the mark or a finder's find.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_panel_test.ps1 -Work <private folder> `
#       -Server <address> -Games "<folder under video>,<folder under video>" [-Dry | -Draw]
#
# -Dry draws ten moments outside the set, to see whether the pictures can be read.
# Without either it says how many moments each game offers and draws nothing. With it, <Work>\test\panel holds the pictures,
# ten to a folder, and <Work>\test\private the list and the key: whoever judges never gets a path to the second.
# From a clean Git checkout, as a job of the worker's queue (training/docs/FLEET.md). Processor only.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Games,
  [switch]$Draw,
  [switch]$Dry,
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
$folders = @($Games -split ',' | ForEach-Object { "\\$Server\video\$($_.Trim())" })
foreach ($p in $folders) { if (-not (Test-Path -LiteralPath $p)) { Stop-Run "refused: $p is not there" } }
New-Item -ItemType Directory -Force "$Work\stage" | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Start-Step @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_panel_test.py')
# the game registry names the games as F:\..., the server's own drive letter; the held sets are found through it
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try {
  $given = @('--game-dir') + $folders + @('--holdout', 'training/holdouts/hare.json', '--registry',
    "\\$Server\video\training_data\game_registry.json", '--holdout-sets-dir', "\\$Server\training\far_label")
  $trials = @(Get-ChildItem "$Work\dry-*\private\list.csv" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
  if ($trials) { $given += @('--seen') + $trials }   # trial pictures were looked at: they are never drawn
  if ($Draw -or $Dry) {
    $more = if ($Dry) { @('--dry') } else { @() }
    $to = if ($Dry) { "$Work\dry-$(Get-Date -Format HHmmss)" } else { "$Work\test" }
    Start-Step (@('-m', 'training.experiments.hare.panel_test', 'draw') + $given + @('--stage', "$Work\stage", '--out', $to, '--require-clean') + $more)
  } else {
    Start-Step (@('-m', 'training.experiments.hare.panel_test', 'count') + $given + @('--sure', '0.4', '0.3', '0.2'))
  }
} finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
Say 'DONE'
