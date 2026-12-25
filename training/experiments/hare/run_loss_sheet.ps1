# Draw the costliest stretches off the ball of a finished whole-game run (run_game_test.ps1), to look at (loss_sheet.py).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_loss_sheet.ps1 `
#       -Work <folder of the whole-game run> -Server <GPU server> -Game '<team folder>\<game folder>' `
#       [-Way hare] [-Cause 'not seen'] [-Count 5]
#
# Writes <Work>\sheets-<way>[-<cause>]\*.jpg. They show players: keep them out of the repository. The recording is
# copied from the server one file at a time and deleted again. Uses the processor for some minutes. Runs from a clean Git
# checkout, as a job of the worker's queue (training/docs/FLEET.md); its account must be able to open the server's shares.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Game,
  [string]$Way = 'hare',
  [string]$Cause,
  [int]$Count = 5,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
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
$from = ($Way -split '-')[0] -replace 'release', 'b'
if ($from -eq 'reference') { Stop-Run 'refused: the reference finds have no rows to draw' }
$env:PYTHONPATH = $repo
$env:PYTHONDONTWRITEBYTECODE = '1'
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_loss_sheet.py', 'tests/test_hare_loss_causes.py', 'tests/test_label_store_guard.py',
      'tests/test_decode_rotation_guard.py')
$info = Get-Content "\\$Server\video\$Game\game.json" -Raw | ConvertFrom-Json
$offset = @{}
foreach ($s in $info.segments) { $offset[$s.seg] = $s.global_offset }
$play = @(foreach ($p in $info.game_state) {
  if ($p.phase -match '_half$') { "$($offset[$p.start[0]] + $p.start[1]):$($offset[$p.end[0]] + $p.end[1])" }
}) -join ','
$call = @('-m', 'training.experiments.hare.loss_sheet', '--causes', "$Work\causes-$Way.json", '--work', "$Work\out\$Way",
          '--marks', "$Work\out\$Way\marks.json", '--finds', "$Work\rows\$from-h1.json", "$Work\rows\$from-h2.json",
          '--game-dir', "\\$Server\video\$Game", '--play', $play, '--stage', "$Work\stage", '--count', "$Count",
          '--out', "$Work\sheets-$Way$(if ($Cause) { '-' + ($Cause -replace '\W+', '-') })",
          '--holdout', 'training/holdouts/hare.json', '--registry', "\\$Server\video\training_data\game_registry.json",
          '--holdout-sets-dir', "\\$Server\training\far_label")
if ($Cause) { $call += '--cause', $Cause }
# the game registry names the games as F:\..., the server's own drive letter; the held sets are found through it
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try { Run $call } finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
Say 'DONE: the sheets are drawn'
