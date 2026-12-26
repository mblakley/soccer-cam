# Runs versions of the path chooser on the saved whole games and writes one table: every test case, right or wrong, better
# or worse than the release (case_table.py). Nothing is searched; the finds and players were saved by run_game_test.ps1.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_cases.ps1 -Store <folder> `
#       -Cases <cases.csv> -Ways release,release-off [-Expect <commit>] [-Add <name=folder,...>] [-Finished <name=folder,...>]
#
# -Ways names ways of run_chooser.ps1; release is always among them. The code is that of this checkout, and its commit names
# the version. Only the ball's path is chosen, no camera, so nothing here is for a film. -Add takes a game in for good: its finds, players, outline, marks and frame rate are copied to
# <Store>\inputs\<name> with a checksum each, from the folder of a run_game_test.ps1 or run_game_path.ps1 job.
# -Expect fails unless the results are those the list has for that commit. -Finished only makes the table, from paths that
# are there already (<folder>\<way>, a game each); they may come from different commits, and the table names each.
#
#   <Store>\inputs\<name>             the saved games, and inputs.json with the checksums; checked before every run
#   <Store>\runs\<commit>             what run_chooser.ps1 wrote with this code; finished parts are kept
#   <Store>\tables\<time>-<commit>    table.csv, new.csv, summary.json and the list used; never overwritten
#
# On the processor, below normal priority, from a clean Git checkout, as a job of the worker's queue
# (training/docs/FLEET.md). Everything in <Store> stays out of the repository.
param(
  [Parameter(Mandatory)][string]$Store,
  [Parameter(Mandatory)][string]$Cases,
  [string[]]$Ways = @('release'),
  [string]$Expect,
  [string[]]$Add = @(),
  [string[]]$Finished = @(),
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Ways = @(@('release') + ($Ways -split ',') | Where-Object { $_ } | Select-Object -Unique)   # a list given with -File arrives as one text
$Add = @($Add -split ',' | Where-Object { $_ })
$Finished = @($Finished -split ',' | Where-Object { $_ })
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
function Run([string]$what, [string[]]$a) {
  Say "run: $what $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $what @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}
function Get-Sums([string]$folder) {
  $sums = [ordered]@{}
  Get-ChildItem $folder -Recurse -File | Where-Object Name -ne 'inputs.json' | Sort-Object FullName | ForEach-Object {
    $sums[$_.FullName.Substring($folder.Length + 1).Replace('\', '/')] = (Get-FileHash -LiteralPath $_.FullName).Hash.ToLower()
  }
  $sums
}

(Get-Process -Id $PID).PriorityClass = 'BelowNormal'   # what it starts inherits this
$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Stop-Run 'refused: not a clean Git checkout' }
$commit = (& git rev-parse HEAD).Substring(0, 8)
if (-not (Test-Path -LiteralPath $Cases)) { Stop-Run "refused: $Cases is not there" }
Say "code $commit; ways: $($Ways -join ', ')"
$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$inputs = "$Store\inputs"
New-Item -ItemType Directory -Force $inputs, "$Store\runs", "$Store\tables" | Out-Null

foreach ($g in $Add) {
  $name, $from = $g -split '=', 2
  $to = "$inputs\$name"
  if (Test-Path $to) { Stop-Run "refused: $name is already there; saved inputs are not replaced" }
  $in = if (Test-Path "$from\segments\game.json") { 'segments' } else { 'in' }
  $files = @("$in\game.json", "$in\ball_labels.jsonl", 'field_polygon.json')
  $files += if ($in -eq 'segments') { 'rows\b-h1.json', 'rows\b-h2.json' } else { 'in\rows-h1.json', 'in\rows-h2.json' }
  $files += @('rows\hare-h1.json', 'rows\hare-h2.json' | Where-Object { Test-Path "$from\$_" })
  foreach ($f in $files) {
    if (-not (Test-Path "$from\$f")) { Stop-Run "refused: $from\$f is missing" }
    New-Item -ItemType Directory -Force (Split-Path "$to.part\$f") | Out-Null
    Copy-Item "$from\$f" "$to.part\$f"
    if ((Get-FileHash "$from\$f").Hash -ne (Get-FileHash "$to.part\$f").Hash) { Stop-Run "refused: $f was not copied whole" }
  }
  [IO.File]::WriteAllText("$to.part\inputs.json", (Get-Sums "$to.part" | ConvertTo-Json))
  Rename-Item "$to.part" $name
  Say "taken in: $name, $($files.Count) files"
}

$from = [ordered]@{}   # name = folder with one folder a way
if ($Finished) {
  foreach ($g in $Finished) { $name, $folder = $g -split '=', 2; $from[$name] = $folder }
} else {
  $names = @(Get-ChildItem $inputs -Directory | Where-Object Name -notlike '*.part' | ForEach-Object Name)
  foreach ($n in $names) {
    $was = Get-Content "$inputs\$n\inputs.json" -Raw | ConvertFrom-Json
    $is = Get-Sums "$inputs\$n"
    $same = @($was.PSObject.Properties).Count -eq $is.Count -and -not ($was.PSObject.Properties | Where-Object { $is[$_.Name] -ne $_.Value })
    if (-not $same) { Stop-Run "refused: the saved inputs of $n are not those that were taken in" }
  }
  $first = @($names | Where-Object { Test-Path "$inputs\$_\rows\hare-h1.json" }) | Select-Object -First 1   # run_chooser.ps1 needs one game with the hare's finds
  if (-not $first) { Stop-Run 'refused: no saved game has the finds of the hare' }
  $more = @($names | Where-Object { $_ -ne $first })
  $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$PSScriptRoot\run_chooser.ps1", '-Work', "$Store\runs\$commit",
         '-GameWork', "$inputs\$first", '-Only', ((@('hare') + $Ways | Select-Object -Unique) -join ','), '-BallOnly', '-Python', $Python)
  if ($more) { $a += @('-MoreGames', (@($more | ForEach-Object { "$_;$inputs\$_" }) -join ',')) }
  $began = Get-Date
  Run 'powershell' $a
  Say "chosen in $([math]::Round(((Get-Date) - $began).TotalMinutes, 1)) minutes: $($names.Count) games"
  $from[$first] = "$Store\runs\$commit\out\game"
  foreach ($n in $more) { $from[$n] = "$Store\runs\$commit\out\$n" }
}
$out = "$Store\tables\$(Get-Date -Format 'yyyyMMdd-HHmmss')-$commit"
$a = @('-u', '-m', 'training.experiments.hare.case_table', '--cases', $Cases, '--out', $out, '--require-clean', '--ways') + $Ways + @('--game')
$a += @($from.Keys | ForEach-Object {
  $info = if (Test-Path "$inputs\$_\segments\game.json") { "$inputs\$_\segments\game.json" } else { "$inputs\$_\in\game.json" }
  "$_=$($from[$_])=$info"
})
if ($Expect) { $a += @('--expect', $Expect) }
if ($Finished) { $a += '--mixed-code' }
Run $Python $a
Copy-Item -LiteralPath $Cases "$out\cases.csv"
Say "DONE: $out"
