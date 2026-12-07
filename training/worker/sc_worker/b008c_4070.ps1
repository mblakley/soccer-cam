# 008c's B detection on the two fit games, on the RTX 4070 laptop (the steward's
# _handoff/4070-008c-jobspec.md, 2026-12-06). One device, Lenovo GameZone mode 3 asserted at
# the start and end of each game, --no-tf32, the propose settings unchanged. A game is re-run
# with the identical command until its .meta.json says complete (propose resumes and drops a
# partly written frame), at most 3 attempts. Outputs go to the server share for import-detect.
# Every guard fails the job: nothing runs on an input or a mode the spec doesn't name.
# -Only limits the run to the named games (plan C', 2026-12-06: the 4070 makes the BU15 fold only);
# -Share is where the outputs are pushed for import (or job_defaults.b008c_share in worker.json).
# The guarded overflow worker runs the same script (2026-12-07) as a queue_runner.ps1 job with -Root <root>
# (its own venv with the laptop venv's pins, the same code export and checkpoint, staged games) and
# -NoPowerMode (a desktop has no laptop power mode). The propose command is identical.
param(
  [string]$Root = 'C:\sc-worker',
  [string]$Out = "$Root\results\b008c",
  [string[]]$Only,
  [string]$Share,
  [switch]$NoPowerMode
)
$ErrorActionPreference = 'Continue'
$sha = '73173e03d5eff18690215ee30b5e0485c5981525'
$code = "$Root\code\73173e03"
$py = "$Root\venv\Scripts\python.exe"
$ckpt = "$Root\inputs\checkpoint_best_ema.pth"
$ckptSha = 'dd4b2c01f09d0cb96e673b935769ecec846a9ee04a2ca5f83754f74697cba839'
$games = [ordered]@{
  'heat__2026.05.30_vs_Fairport_away'      = "$Root\games\2026.05.30 - vs Fairport (away)"
  'heat__2026.06.07_vs_BU15_-_Flaitz_away' = "$Root\games\2026.06.07 - vs BU15 - Flaitz (away)"
}
New-Item -ItemType Directory -Force $Out | Out-Null
$st = Join-Path $Out 'status.log'
# Every status line also goes to stdout, so the queue's <job>.log shows progress while it runs.
function St([string]$m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; $l | Add-Content $st; Write-Output $l }
function Fail([string]$m) { St "FAILED: $m"; exit 2 }
if (-not $Share) {
  try {
    $worker = Get-Content -LiteralPath "$Root\runner\worker.json" -Encoding UTF8 -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    $Share = $worker.job_defaults.b008c_share
  } catch { Fail "could not read b008c push destination: $($_.Exception.Message)" }
}
if (-not $Share -or -not [IO.Path]::IsPathRooted($Share)) { Fail 'set -Share or worker.json job_defaults.b008c_share to an absolute path' }
function Mode {
  $gz = Get-CimInstance -Namespace root\WMI -ClassName LENOVO_GAMEZONE_DATA | Select-Object -First 1
  (Invoke-CimMethod -InputObject $gz -MethodName GetSmartFanMode).Data
}
function CheckMode([string]$when) {
  if ($NoPowerMode) { St "power mode not checked ($when, -NoPowerMode)"; return }
  $m = Mode
  St "power mode $m ($when)"
  if ($m -ne 3) { Fail "power mode $m at $when, expected 3 (Performance)" }
}
if ($Only) {
  foreach ($g in $Only) { if (-not $games.Contains($g)) { Fail "-Only names $g, which is not one of this job's games" } }
  foreach ($g in @($games.Keys)) { if ($Only -notcontains $g) { $games.Remove($g) } }
  St "only: $($games.Keys -join ', ')"
}
function Complete([string]$jsonl) {
  $mp = "$jsonl.meta.json"
  if (-not (Test-Path $mp)) { return $false }
  try { return [bool]((Get-Content $mp -Raw | ConvertFrom-Json).complete) } catch { return $false }
}

if ((Get-Content "$code\REVISION" -Raw).Trim() -ne $sha) { Fail "code at $code is not $sha" }
if ((Get-FileHash $ckpt -Algorithm SHA256).Hash.ToLower() -ne $ckptSha) { Fail 'checkpoint sha256' }
$drv = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) -join ''
St "START code $sha; gpu+driver: $drv"

$env:PYTHONPATH = $code
$env:PATH = "$Root\venv\Lib\site-packages\torch\lib;$env:PATH"
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
Push-Location $code
foreach ($gid in $games.Keys) {
  $dir = $games[$gid]
  $jsonl = Join-Path $Out "B_$gid.jsonl"
  CheckMode "start $gid"
  $t0 = Get-Date
  $attempt = 0
  while (-not (Complete $jsonl)) {
    $attempt++
    if ($attempt -gt 3) { Fail "$gid not complete after 3 attempts" }
    St "$gid attempt $attempt"
    $log = Join-Path $Out "propose_$gid.log"
    & $py -m training.cli.clean_label_proposals propose --labeler rfdetr --variant Small --weights $ckpt `
      --expect-weights-sha $ckptSha --no-hwaccel --no-tf32 --game-dir $dir --frames active `
      --ko-guard-s 0.0 --grid-anchor clip --stride 4 --floor 0.05 --tile 560 --out $jsonl 2>&1 |
      ForEach-Object { $l = "$_"; Add-Content $log $l; Write-Output $l }
    St "$gid attempt $attempt rc=$LASTEXITCODE"
  }
  CheckMode "end $gid"
  $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
  $last = Get-Content (Join-Path $Out "propose_$gid.log") | Where-Object { $_ -match 's/frame|^done ' } | Select-Object -Last 2
  St "$gid complete in $min min; $($last -join ' | ')"
}
Pop-Location

$drv2 = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) -join ''
if ($drv2 -ne $drv) { Fail "gpu/driver changed during the run: $drv -> $drv2" }
New-Item -ItemType Directory -Force $share -ErrorAction SilentlyContinue | Out-Null
foreach ($gid in $games.Keys) {
  foreach ($f in "B_$gid.jsonl", "B_$gid.jsonl.meta.json") {
    Copy-Item (Join-Path $Out $f) (Join-Path $share $f) -Force
    $a = (Get-FileHash (Join-Path $Out $f)).Hash; $b = (Get-FileHash (Join-Path $share $f)).Hash
    if ($a -ne $b) { Fail "copy of $f to the share differs" }
    St "pushed $f sha256 $($a.ToLower())"
  }
}
St 'DONE'
exit 0
