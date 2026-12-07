# The 4070 laptop's first measurement: GPU smoke test, B's ONNX detection on the
# calibration clip (TF32 on, then off; as F-OP's 090), then 008c's propose settings
# on 400 active frames of Fairport 05.30. A GPU timeline (temperature, clocks, power,
# throttle reasons, every 5 s) runs through all of it. Results go to the server share.
# -Tag names the results folder (here and on the share). -ExpectMode is the Lenovo GameZone
# smart-fan mode the run declares (FLEET.md section 8.4): it is read at the start and the
# end, both reads go in status.log, and the run fails if either differs.
# -Game is the game folder under C:\sc-worker\games for the propose step; -ProposeOnly skips
# the B.onnx calibration runs.
param([string]$Code = 'C:\sc-worker\code\8db85f72', [string]$Tag = 'm4070', [int]$ExpectMode = 0,
      [string]$Game = '2026.05.30 - vs Fairport (away)', [switch]$ProposeOnly)
$ErrorActionPreference = 'Continue'
$py = 'C:\sc-worker\venv\Scripts\python.exe'
$in = 'C:\sc-worker\inputs'
$out = "C:\sc-worker\results\$Tag"
$share = "\\192.168.86.152\training\deploy\results\$Tag"
$bench = 'C:\sc-worker\tools\gpu_stage_bench.py'
New-Item -ItemType Directory -Force $out, 'C:\sc-worker\scratch' | Out-Null
$st = Join-Path $out 'status.log'
function St([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Add-Content $st; Write-Output $m }
function Fail([string]$m) { St "FAILED: $m"; Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue; exit 2 }

# pinned inputs
$want = @{
  "$in\B.onnx" = '0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30'
  "$in\checkpoint_best_ema.pth" = 'dd4b2c01f09d0cb96e673b935769ecec846a9ee04a2ca5f83754f74697cba839'
  "$in\calib\calib_seg03_first120s.mp4" = '8479b50ce8736a2d519b9e67da5f5e721ba3d479c36835e265b062f1cbbbfaa2'
  "$in\calib\game.json" = 'e885695c8230d60e21c95133ddbfe27663d161ebb7759ff4265ec6767961340a'
  $bench = '4c6baee06af9c4d9ec8ce115ee3bb7dbbeea6622b61842d05fd09c90ee65ec05'
}
$smi = $null
foreach ($k in $want.Keys) {
  $h = (Get-FileHash $k -Algorithm SHA256 -ErrorAction SilentlyContinue).Hash
  if (-not $h -or $h.ToLower() -ne $want[$k]) { Fail "$k sha256 $h != $($want[$k])" }
}
function CheckMode([string]$when) {
  $gz = Get-CimInstance -Namespace root\WMI -ClassName LENOVO_GAMEZONE_DATA | Select-Object -First 1
  $m = (Invoke-CimMethod -InputObject $gz -MethodName GetSmartFanMode).Data
  St "power mode $m ($when)" | Out-Null
  if ($ExpectMode -and $m -ne $ExpectMode) { Fail "power mode $m at $when, expected $ExpectMode" }
}
St "START code $(Get-Content "$Code\REVISION")" | Out-Null
CheckMode 'start'
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active', '--format=csv', '-l', '5', '-f', "$out\gpu_timeline.csv" -NoNewWindow -PassThru

$env:PYTHONPATH = $Code
# ORT's CUDA provider finds cuDNN and cuBLAS in torch's lib folder only through PATH
$env:PATH = "C:\sc-worker\venv\Lib\site-packages\torch\lib;$env:PATH"
$env:PYTHONUNBUFFERED = '1'
Push-Location $Code
function Py([string]$tag, [string[]]$a) {
  $log = Join-Path $out "$tag.log"
  & $py @a *> $log
  $rc = $LASTEXITCODE
  St "$tag rc=$rc" | Out-Null
  return $rc
}

# 1. smoke
$smoke = @'
import json, torch, onnxruntime as ort, numpy as np, time
r = {"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available(),
     "device_name": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
     "ort": ort.__version__, "ort_providers": ort.get_available_providers()}
x = torch.randn(4096, 4096, device="cuda"); torch.cuda.synchronize(); t = time.time()
y = x @ x; torch.cuda.synchronize(); t = time.time()
for _ in range(20): y = x @ x
torch.cuda.synchronize(); r["fp32_matmul_tflops_tf32_off"] = round(20 * 2 * 4096**3 / (time.time() - t) / 1e12, 2)
s = ort.InferenceSession(r"C:\sc-worker\inputs\B.onnx", providers=["CUDAExecutionProvider"])
r["B_session_providers"] = s.get_providers()
print(json.dumps(r))
'@
Set-Content 'C:\sc-worker\scratch\smoke.py' $smoke
if ((Py 'smoke' @('C:\sc-worker\scratch\smoke.py')) -ne 0) { Fail 'smoke' }
Get-Content (Join-Path $out 'smoke.log') | Select-Object -Last 1 | Set-Content (Join-Path $out 'smoke.json')

# 2. B's ONNX detection on the calibration clip, as 090 on F-OP
$calib = if ($ProposeOnly) { @() } else { @(@('A_tf32_on', @()), @('B_tf32_off', @('--cuda-option', 'use_tf32=0'))) }
foreach ($r in $calib) {
  $a = @($bench, 'detect', '--video', "$in\calib\calib_seg03_first120s.mp4", '--model', "$in\B.onnx",
         '--game-json', "$in\calib\game.json", '--stride', '4', '--out', "$out\$($r[0]).report.json",
         '--cands-out', "$out\$($r[0]).cands.json", '--label', "4070 laptop $($r[0])") + $r[1]
  if ((Py $r[0] $a) -ne 0) { Fail $r[0] }
}

# 3. 008c's propose settings (b_arm.DETECT_ARGS) on 400 frames of Fairport 05.30, under the load sampler
$props = 'C:\sc-worker\scratch\fair_props.jsonl'
Remove-Item "$props*" -ErrorAction SilentlyContinue
$a = @($bench, 'profile', '--out', "$out\propose.profile.json", '--label', "4070 laptop propose 008c settings: $Game", '--',
       $py, '-m', 'training.cli.clean_label_proposals', 'propose', '--labeler', 'rfdetr', '--variant', 'Small',
       '--weights', "$in\checkpoint_best_ema.pth", '--expect-weights-sha', $want["$in\checkpoint_best_ema.pth"],
       '--no-hwaccel', '--no-tf32', '--game-dir', "C:\sc-worker\games\$Game",
       '--frames', 'active', '--ko-guard-s', '0', '--grid-anchor', 'clip', '--stride', '4',
       '--floor', '0.05', '--tile', '560', '--overlap', '64', '--batch', '8', '--top-k', '20',
       '--max-frames', '400', '--out', $props)
if ((Py 'propose' $a) -ne 0) { Fail 'propose' }

Pop-Location
CheckMode 'end'
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
Remove-Item "$props*" -ErrorAction SilentlyContinue
$files = Get-ChildItem $out -File | Where-Object Name -ne 'done.json' | ForEach-Object { @{ name = $_.Name; sha256 = (Get-FileHash $_.FullName).Hash.ToLower() } }
@{ code = (Get-Content "$Code\REVISION"); files = $files; finished = (Get-Date).ToString('o') } | ConvertTo-Json -Depth 4 | Set-Content "$out\done.json"
St 'DONE'
& robocopy $out $share /E /R:3 /W:10 /NFL /NDL /NP | Out-Null
if ($LASTEXITCODE -ge 8) { St "copy to $share failed (robocopy $LASTEXITCODE)"; exit 5 }
St "results copied to $share"
exit 0
