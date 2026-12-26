# One training round on a GPU worker: build the training set, then train and score each arm.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\experiments\hare\run_round.ps1 `
#       -Spec <spec.json> -Work <private folder> -Server <GPU server> `
#       -Practice '<team folder>\<game folder>','...'
#
# Run it from a clean Git checkout set up with `uv sync --frozen --extra ml`, as a job of the
# worker's queue (training/docs/FLEET.md). The
# account must be able to open the server's shares. Two arms are trained on the same data:
# "with" the checked wrong finds, and "without" them (-Drop). With -BallPx 10,6 the arms are "sized10",
# "sized6" (crops shrunk until the expected ball is about that wide) and "plain" instead. Each finished model is scored on the
# practice games, which must not be in the spec; held-out games are never scored here.
# -Unpacked keeps the training windows as plain pixels in <Work>\unpacked (about 5 MB a sample): the same
# training, but they are unpacked only once. Delete that folder after the round.
# -NoneNear trains one arm on the finished data of <Work>: "none", like "plain" but without the machine-made positions near
# the camera (reference_check.py none writes the list, <Work>\none-near.json). Compare it with "plain" of the same seeds.
# -Set <name> -LeaveOut <game ids> trains on the finished data of <Work> without these games. -Absent names games that must not be in
# the data at all, so that all unseen games are checked. -Arms says what is trained: "plain", "sized10" (crops shrunk until the ball is
# 10 px wide) or "no-unchecked-near", "no-filled-in" (plain without a kind of position, reference_check.py leave-out);
# "level-no-unchecked-near" also draws the near positions that stay more often, so that near and far keep their shares;
# "clean" leaves out what a reference model placed with a score under 0.9 and what was filled in between marks, at the same shares. Runs are
# <Work>\runs\<arm>-<name>_s<seed>. All arms are trained first, then scored side by side at every mark of the practice games, which
# may be the games left out: <Work>\scores\<arm>-<name>_s<seed>. arms_at_marks.py makes the table. On the processor three models take
# about 40 minutes for three games; -ScoreProvider CUDAExecutionProvider scores on the card.
# -Mined <folder of run_mine_finds.ps1> -HoldBack <game ids> allows arms that end in "-mined" or "-random": the arm named before that, and as
# many examples without a ball more (mine_finds.py join). Their data is <Work>\data-<arm>-<name>, with the old files linked.
# An arm that ends in "-xy" is the arm named before that, on the same data, with the place in the panorama as two more channels (train.py --pos).
# -Publish <folder> (with -Set) puts each trained model there, hare.onnx first and manifest.json last, and scores nothing: another machine does
# that (run_scores.ps1), while this one trains the next.
# Safe to run again: finished models and scores are kept, an unfinished one is set aside.
param(
  [Parameter(Mandatory)][string]$Spec,
  [Parameter(Mandatory)][string]$Work,
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string[]]$Practice,
  [int[]]$Seeds = @(0, 1, 2),
  [string]$Drop = 'checked,screened',
  [string[]]$BallPx = @(),
  [string]$Python,
  [int]$Workers = 8,
  [switch]$Unpacked,
  [switch]$NoneNear,
  [string]$Set,
  [string[]]$LeaveOut = @(),
  [string[]]$Absent = @(),
  [string[]]$Arms = @('plain'),
  [string]$ScoreProvider = 'CPUExecutionProvider',
  [string]$Mined,
  [string[]]$HoldBack = @(),
  [int]$MostPairs = 8311,
  [string]$Publish,
  [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..\..").Path
Set-Location $repo
if (-not $Python) { $Python = "$repo\.venv\Scripts\python.exe" }
# `powershell -File` hands over a comma list as one string
$Practice = @($Practice | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$BallPx = @($BallPx | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$todo = if ($BallPx) { @($BallPx | ForEach-Object { "sized$_" }) + 'plain' } else { 'with', 'without' }
if ($NoneNear) { $todo = @('none') }
$LeaveOut = @($LeaveOut | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Absent = @($Absent | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$HoldBack = @($HoldBack | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($Set) {
  $todo = @($Arms | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
  if ($NoneNear -or $BuildOnly -or $BallPx -or -not $LeaveOut -or $Set -notmatch '^[a-z0-9]+$' -or ($todo -notmatch '^(plain|clean|sized\d+|(level-)?no-[a-z-]+)$')) {
    Write-Output 'refused: -Set is one word, needs -LeaveOut and known -Arms, and goes with no -NoneNear, -BuildOnly or -BallPx'; exit 2
  }
  if (@($todo -match '-(mined|random)(-xy)?$') -and -not ($Mined -and $HoldBack)) { Write-Output 'refused: the arms -mined and -random need -Mined and -HoldBack'; exit 2 }
} elseif ($LeaveOut -or $Absent -or $Publish) { Write-Output 'refused: -LeaveOut, -Absent and -Publish need -Set'; exit 2 }

. "$PSScriptRoot\run_together.ps1"

function Say([string]$m) { Write-Output "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
function Stop-Run([string]$m) { Say $m; exit 2 }
. "$PSScriptRoot\copy_clip.ps1"
function Run([string[]]$a) {
  Say "run: $($a -join ' ')"
  $ErrorActionPreference = 'Continue'   # a warning on stderr is not a failure; the exit code is
  & $Python -u -m @a 2>&1 | ForEach-Object { "$_" }
  if ($LASTEXITCODE -ne 0) { Say "FAILED: exit code $LASTEXITCODE"; exit $LASTEXITCODE }
}

$dirty = & git status --porcelain
if ($LASTEXITCODE -ne 0 -or $dirty) { Say 'refused: not a clean Git checkout'; exit 2 }
Say "code $(& git rev-parse HEAD)"

$env:PYTHONPATH = $repo
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$(Split-Path (Split-Path $Python))\Lib\site-packages\torch\lib;$env:PATH"

# everything a later step needs, checked before the first long one
& $Python -c "import av, cv2, onnx, onnxruntime, torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'onnx', onnx.__version__)"
if ($LASTEXITCODE -ne 0) { Say 'refused: the Python environment cannot train and export a model'; exit 2 }

# the game registry and build specs name videos as F:\..., the server's own drive letter
$mapped = $false
if (-not (Test-Path 'F:\')) {
  New-PSDrive -Name F -PSProvider FileSystem -Root "\\$Server\video" -Persist -Scope Global | Out-Null
  $mapped = $true
}
try {
  $held = '--holdout', 'training/holdouts/hare.json',
          '--registry', 'F:\training_data\game_registry.json',
          '--holdout-sets-dir', "\\$Server\training\far_label"
  $games = @($Practice | ForEach-Object { "F:\$_" })
  $trained = @((Get-Content $Spec -Raw | ConvertFrom-Json).games | ForEach-Object { $_.game_id })
  foreach ($g in $games) {
    $id = (Get-Content "$g\game.json" -Raw | ConvertFrom-Json).game_id
    if ($trained -contains $id -and $id -notin $LeaveOut) { Say "refused: practice game $id is in the training spec"; exit 2 }
  }

  $data = Join-Path $Work 'data'
  $without = Join-Path $Work 'none-near.json'
  if ($NoneNear) {
    if (-not (Test-Path "$data\manifest.json")) { Say 'refused: -NoneNear needs finished data'; exit 2 }
    if (-not (Test-Path $without)) { Run @('training.experiments.hare.reference_check', 'none', '--data', $data, '--out', $without) }
  } elseif ($Set) {
    if (-not (Test-Path "$data\manifest.json")) { Say 'refused: -Set needs finished data'; exit 2 }
    foreach ($arm in @($todo -replace '-xy$', '' | Select-Object -Unique)) {
      $kind = $arm -replace '-(mined|random)$', ''
      $chosen = "$Work\set-$Set-$arm.json"
      if ($kind -ne $arm) {
        if ((Test-Path $chosen) -and (Test-Path "$data-$arm-$Set\manifest.json")) { Say "kept: the data of $arm"; continue }
        foreach ($old in $chosen, "$data-$arm-$Set") { if (Test-Path $old) { Rename-Item $old "$(Split-Path $old -Leaf).unfinished-$(Get-Date -Format HHmmss)" } }
        $chosen = "$Work\set-$Set-$arm-before.json"
      }
      $a = @('training.experiments.hare.reference_check', 'leave-out', '--data', $data, '--out', $chosen, '--games') + $LeaveOut
      if ($Absent) { $a += @('--absent') + $Absent }
      if ($kind -match '^(level-)?no-(.+)$') { $a += '--drop', $Matches[2]; if ($Matches[1]) { $a += '--level' } }
      if ($kind -eq 'clean') { $a += '--drop', 'unsure', 'filled-in', '--level' }
      Run $a
      if ($kind -ne $arm) {
        Run (@('training.experiments.hare.mine_finds', 'join', '--data', $data, '--selection', $chosen, '--mined', $Mined, '--part', ($arm -split '-')[-1],
               '--most', "$MostPairs", '--out', "$data-$arm-$Set", '--out-selection', "$Work\set-$Set-$arm.json", '--hold-back') + $HoldBack)
      }
    }
  } else { Run (@('training.experiments.hare.build_clips', '--spec', $Spec, '--out', $data,
         '--stage', (Join-Path $Work 'stage'), '--hwaccel') + $held) }
  if ($BuildOnly) { Say 'DONE: build only'; exit 0 }

  foreach ($seed in $Seeds) {
    foreach ($arm in $todo) {
      $name = if ($Set) { "$arm-${Set}_s$seed" } else { "${arm}_s$seed" }
      $out = Join-Path $Work "runs\$name"
      if (-not (Test-Path "$out\manifest.json")) {
        if (Test-Path $out) { Rename-Item $out "$(Split-Path $out -Leaf).unfinished-$(Get-Date -Format HHmmss)" }
        $taught = $arm -replace '-xy$', ''
        $from = if ($Set -and $taught -match '-(mined|random)$') { "$data-$taught-$Set" } else { $data }
        $a = @('training.experiments.hare.train', '--data', $from, '--out', $out,
               '--holdout', 'training/holdouts/hare.json', '--epochs', '30', '--crop', '256',
               '--workers', "$Workers", '--seed', "$seed", '--require-clean')
        if ($Unpacked) { $a += '--unpacked', (Join-Path $Work 'unpacked') }
        if ($arm -eq 'none') { $a += '--selection', $without }
        if ($Set) { $a += '--selection', "$Work\set-$Set-$taught.json" }
        if ($taught -ne $arm) { $a += '--pos' }
        if ($arm -eq 'without') { $a += '--drop-label', $Drop }
        if ($arm -match '^sized(.+)$') { $a += '--ball-px', $Matches[1] }
        Run $a
      }
      if ($Publish) {
        New-Item -ItemType Directory -Force "$Publish\$name" | Out-Null
        foreach ($f in 'hare.onnx', 'manifest.json') { Copy-Clip (Get-Item -LiteralPath "$out\$f") "$Publish\$name\$f" }
      }
      if ($Set) { Say "TRAINED $name"; continue }
      $score = Join-Path $Work "scores\$name"
      if (-not (Test-Path "$score\total.json")) {
        if (Test-Path $score) { Rename-Item $score "$(Split-Path $score -Leaf).unfinished-$(Get-Date -Format HHmmss)" }
        Run (@('training.experiments.hare.field_score', '--game-dir') + $games +
             @('--run', $out, '--stage', (Join-Path $Work 'stage'), '--out', $score,
               '--threads', '8', '--require-clean'))
      }
      Say "DONE $arm seed $seed"
    }
  }
  if ($Set -and -not $Publish) {   # every mark of these games, with the floor of a whole-game search
    $calls = @()
    foreach ($seed in $Seeds) {
      foreach ($arm in $todo) {
        $name = "$arm-${Set}_s$seed"; $score = "$Work\scores\$name"
        if (Test-Path "$score\total.json") { continue }
        if (Test-Path $score) { Rename-Item $score "$name.unfinished-$(Get-Date -Format HHmmss)" }
        $calls += , (@('-m', 'training.experiments.hare.field_score', '--game-dir') + $games +
          @('--run', "$Work\runs\$name", '--stage', "$Work\stage", '--out', $score, '--far', '100000', '--floor', '0.05', '--threads', '5', '--provider', $ScoreProvider, '--require-clean'))
      }
    }
    for ($i = 0; $i -lt $calls.Count; $i += 3) { Run-Together @($calls[$i..([math]::Min($i + 2, $calls.Count - 1))]) "$Work\logs\$Set-$i-$(Get-Date -Format HHmmss)" }
  }
  Say 'DONE: round finished'
} finally {
  if ($mapped) { Remove-PSDrive F -Force -ErrorAction SilentlyContinue }
}
