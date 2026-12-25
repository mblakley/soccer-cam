# Check saved finds and players before a path is chosen from them, or write the fixed minute anew.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_instrument_check.ps1 `
#       -Work <private folder> -Plan <Work>\plan.json
#   ... -Work <private folder> -MinuteFrom <rows.json> -Field <field_polygon.json> -Fps 19.942 -First 1200
#
# plan.json lists the checks: [{"name": "...", "must": "pass" or "refuse", "args": ["--game-dir", "...", ...]}], with the
# options of instrument_check.py except --out. Each writes <Work>\<name>.json. The job fails if one comes out other than
# it must: a check that lets a known broken input through is itself broken. The second form writes <Work>\fixed_minute.json,
# which is committed as training\experiments\hare\fixed_minute.json. Runs on the processor, from a clean Git checkout, as a
# job of the worker's queue (training/docs/FLEET.md).
param(
  [Parameter(Mandatory)][string]$Work,
  [string]$Plan,
  [string]$MinuteFrom,
  [string]$Field,
  [double]$Fps,
  [int]$First,
  [int[]]$Size = @(7680, 2160),
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Get-Exit([string[]]$a) {
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u @a 2>&1 | ForEach-Object { Write-Host "$_" }
  $LASTEXITCODE
}
$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
if ([bool]$Plan -eq [bool]$MinuteFrom) { Stop-Run 'refused: give -Plan or -MinuteFrom' }
Say "code $(& git rev-parse HEAD)"
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$code = Get-Exit @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest", 'tests/test_hare_instrument_check.py',
                   'tests/test_hare_clip_path.py', 'tests/test_hare_game_table.py', 'tests/test_hare_loss_causes.py', 'tests/test_hare_release_check.py')
if ($code -ne 0) { Stop-Run "FAILED: the tests, exit code $code" }
$module = 'training.experiments.hare.instrument_check'
if ($MinuteFrom) {
  $code = Get-Exit @('-m', $module, 'make', '--players', $MinuteFrom, '--finds', $MinuteFrom, '--field', $Field, '--size', "$($Size[0])",
                     "$($Size[1])", '--fps', "$Fps", '--first', "$First", '--every', '8', '--out', "$Work\fixed_minute.json")
  if ($code -ne 0) { Stop-Run "FAILED: exit code $code" }
  Say 'DONE: the fixed minute is written'
  exit 0
}
$bad = @()
foreach ($c in (Get-Content $Plan -Raw | ConvertFrom-Json)) {
  if ($c.must -notin 'pass', 'refuse') { Stop-Run "refused: $($c.name) must pass or refuse" }
  Say "check: $($c.name), must $($c.must)"
  $out = "$Work\$($c.name).json"
  if (Test-Path $out) { Remove-Item -LiteralPath $out }
  $code = Get-Exit (@('-m', $module, 'check') + @($c.args) + @('--out', $out, '--require-clean'))
  if (-not (Test-Path $out)) { Stop-Run "FAILED: $($c.name) ended without a result, exit code $code" }
  $wrong = @((Get-Content $out -Raw | ConvertFrom-Json).wrong)
  if (($c.must -eq 'pass') -ne ($wrong.Count -eq 0)) { $bad += $c.name }
}
if ($bad) { Stop-Run "FAILED: came out other than they must: $($bad -join ', ')" }
Say 'DONE: every check came out as it must'
