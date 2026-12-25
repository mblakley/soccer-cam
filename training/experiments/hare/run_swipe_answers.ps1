# Read every answer given on the swipe page, for the next training set and for the scores (swipe_answers.py).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_swipe_answers.ps1 `
#       -Work <private folder> -Server <GPU server> -Games '<team folder>\<game folder>,<...>'
#
# -Games names the practice games the sets are about; a game with answers that is missing stops the run. Writes
# <Work>\answers\<game>.answers.json (for review_picks checked --answers), <game>.balls.jsonl (for "answers" in
# build_clips' spec), summary.json, and <Work>\doubtful_marks.json, which is committed as
# training\experiments\hare\doubtful_marks.json after a look at what changed. Nothing on the server is written.
# Uses the processor for about a minute. Runs from a clean Git checkout, as a job of the worker's queue
# (training/docs/FLEET.md); its account must be able to open the server's shares.
param(
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string[]]$Games,
  [string]$Python
)
$ErrorActionPreference = 'Stop'
$Games = @($Games -split ',' | Where-Object { $_ })   # a list given with -File arrives as one text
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
if (Test-Path "$Work\answers") { Stop-Run "refused: $Work\answers exists" }
New-Item -ItemType Directory -Force $Work | Out-Null
$env:PYTHONPATH = $repo
$env:PYTHONDONTWRITEBYTECODE = '1'
Run @('-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', "$Work\pytest",
      'tests/test_hare_swipe_answers.py', 'tests/test_hare_field_score.py', 'tests/test_hare_clip_path.py',
      'tests/test_hare_film_score.py', 'tests/test_hare_follow_score.py', 'tests/test_label_store_guard.py',
      'tests/test_decode_rotation_guard.py')
# the game registry names the games as F:\..., the server's own drive letter; the held sets are found through it
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try {
  Run (@('-m', 'training.experiments.hare.swipe_answers', '--root', "\\$Server\training\ball_pick",
         '--out', "$Work\answers", '--doubtful', "$Work\doubtful_marks.json",
         '--holdout', 'training/holdouts/hare.json', '--registry', "\\$Server\video\training_data\game_registry.json",
         '--holdout-sets-dir', "\\$Server\training\far_label", '--game-dir') +
       @($Games | ForEach-Object { "\\$Server\video\$_" }))
} finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
Say 'DONE: every answer read'
