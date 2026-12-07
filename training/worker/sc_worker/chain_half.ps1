# The detection step of one B gate half (pinned B.onnx) on this worker's GPU,
# from a game's staged input set (training/cli/stage_half_clips.py), pushed with produced_on.json.
# Use the game's approved B_selB selector in a separate CPU replay from these detections.
# EXP-BALL-82 J2 (training/docs/EXPERIMENTS.md). The guards are the 4070 Chili half's (gate amendment 8):
# - code: the gate's chain code export (73173e03, REVISION checked); the venv's onnxruntime, av, numpy and
#   opencv versions asserted; TF32 off (NVIDIA_TF32_OVERRIDE=0); the CUDA provider read from the run log;
#   ball_detect must report ok=True;
# - GPU: torch's device name must equal -ExpectGpu (the GPU the experiment entry places this game on);
#   the driver must not change during the run; on a laptop the power mode reads Performance (3) at start
#   and end (-NoPowerMode on a desktop, recorded as not checked);
# - inputs: every file checked against the staged SHA256SUMS.txt, B.onnx against its pin, the clip against
#   sources.json; game.json's video_rotation must be 0 (this chain reads the clip as stored; a rotated game
#   is refused, never guessed);
# - space: free space on the work drive at least twice the clip's size plus 5 GB, before copying;
# - output: field polygon, detections and produced_on.json (game, game.json sha256, clip with its segments
#   and their sha256s, the grid, B.onnx sha256, GPU, driver, power mode, load profile),
#   pushed file by file as .tmp, sha256-checked, renamed; produced_on.json last. A half already pushed
#   (produced_on.json present) is refused; a partial push is set aside, never overwritten.
# - clean-up: in finally, the half's local clip, work dir and outputs are deleted, pass or fail.
# A half cannot resume: an interrupted half is re-run whole. Exit 0 = made and pushed; 1 = any failure.
param(
  [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_.\-]+__h[12]$')][string]$Stem,
  [Parameter(Mandatory)][string]$In,    # the game's staged dir (SHA256SUMS.txt, sources.json, game.json, clips, B.onnx)
  [Parameter(Mandatory)][string]$Out,   # push root; this half goes to $Out\$ExpectGpu\$Stem
  [Parameter(Mandatory)][ValidateSet('NVIDIA GeForce RTX 3060 Ti', 'NVIDIA GeForce RTX 4070 Laptop GPU')][string]$ExpectGpu,
  [string]$Root = 'C:\sc-worker',
  [switch]$NoPowerMode
)
$ErrorActionPreference = 'Stop'
$codeSha = '73173e03d5eff18690215ee30b5e0485c5981525'
$pin = '0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30'
$wantVersions = '1.24.4 19.0.2 2.5.5 5.1.0'   # onnxruntime av numpy opencv: the server chain venv's
$code = "$Root\code\$($codeSha.Substring(0, 8))"
$py = "$Root\venv\Scripts\python.exe"
$w = "$Root\work\chain_half"
$inL = "$w\in\$Stem"
$wd = "$w\wd\$Stem"
$outL = "$w\out\$Stem"
$prof = "$w\prof\$Stem"
$dst = Join-Path (Join-Path $Out $ExpectGpu) $Stem
$rc = 1
$smi = $null; $sampler = $null

function Say([string]$m) { Write-Output "$(Get-Date -Format 's') $m" }
function Native([scriptblock]$b) {
  # Windows PowerShell 5.1 turns a native command's stderr into a terminating error under 'Stop'
  $ErrorActionPreference = 'Continue'
  $o = & $b 2>$null
  $c = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  if ($c -ne 0) { throw "native call exit $c : $b" }
  return $o
}
function Sha([string]$p) { (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() }
function Mode {
  $gz = Get-CimInstance -Namespace root\WMI -ClassName LENOVO_GAMEZONE_DATA | Select-Object -First 1
  [int](Invoke-CimMethod -InputObject $gz -MethodName GetSmartFanMode).Data
}
function CheckMode([string]$when) {
  # returns only the value to record; the caller logs it
  if ($NoPowerMode) { return 'not checked (-NoPowerMode)' }
  $m = Mode
  if ($m -ne 3) { throw "power mode $m at $when, not 3 (Performance)" }
  return $m
}

try {
  $gid = $Stem -replace '__h[12]$', ''
  Say "START $Stem on $env:COMPUTERNAME (expect GPU '$ExpectGpu')"
  if (Test-Path "$dst\produced_on.json") { throw "$dst already holds a pushed half; set it aside to re-run" }
  if (Test-Path $dst) {
    $aside = "$dst.partial_$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    Rename-Item $dst $aside
    Say "a partial push was set aside as $aside"
  }
  if ((Get-Content "$code\REVISION" -Raw).Trim() -ne $codeSha) { throw "$code is not $codeSha" }

  $tl = "$Root\venv\Lib\site-packages\torch\lib"
  if (-not (Test-Path "$tl\cudnn64_9.dll")) { throw "no cudnn64_9.dll in $tl" }
  $env:PATH = "$tl;$env:PATH"
  $env:NVIDIA_TF32_OVERRIDE = '0'
  $env:PYTHONPATH = $code
  $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'; $env:PYTHONUNBUFFERED = '1'
  $v = (Native { & $py -c "import onnxruntime as o, av, numpy, cv2; print(o.__version__, av.__version__, numpy.__version__, cv2.__version__)" }) -join ''
  if ($v.Trim() -ne $wantVersions) { throw "venv versions '$v' are not '$wantVersions'" }
  $gpu = ((Native { & $py -c "import torch; print(torch.cuda.get_device_name(0))" }) -join '').Trim()
  if ($gpu -ne $ExpectGpu) { throw "GPU '$gpu' is not '$ExpectGpu'" }
  $driver = ((Native { & nvidia-smi --query-gpu=driver_version --format=csv,noheader }) -join '').Trim()
  $modeStart = CheckMode 'start'
  Say "power mode at start: $modeStart"
  Say "gpu $gpu, driver $driver, venv $v"

  # inputs, by the staged SHA256SUMS
  $sums = @{}
  foreach ($line in Get-Content "$In\SHA256SUMS.txt") {
    if (-not $line.Trim()) { continue }
    $h, $n = $line -split '\s+', 2
    $sums[$n.Trim()] = $h.ToLower()
  }
  $need = 'game.json', 'sources.json', 'B.onnx', "$Stem.mp4", "$Stem.json"
  foreach ($n in $need) { if (-not $sums.ContainsKey($n)) { throw "SHA256SUMS.txt has no $n" } }
  if ($sums['B.onnx'] -ne $pin) { throw "staged B.onnx is $($sums['B.onnx']), not the pinned $pin" }
  $clipBytes = (Get-Item "$In\$Stem.mp4").Length
  $drive = (Get-Item $Root).PSDrive.Name
  $free = (Get-PSDrive $drive).Free
  $needBytes = 2 * $clipBytes + 5GB
  if ($free -lt $needBytes) { throw "free space on ${drive}: $([int]($free/1GB)) GB < $([int]($needBytes/1GB)) GB (2 x clip + 5 GB)" }
  foreach ($d in $inL, $wd, $outL, $prof) { if (Test-Path $d) { Remove-Item $d -Recurse -Force } ; New-Item -ItemType Directory -Force $d | Out-Null }
  foreach ($n in $need) {
    Copy-Item -LiteralPath "$In\$n" "$inL\$n"
    if ((Sha "$inL\$n") -ne $sums[$n]) { throw "checksum $n" }
  }
  Say "inputs verified against SHA256SUMS.txt ($([math]::Round($clipBytes/1GB,1)) GB clip)"
  $gj = Get-Content "$inL\game.json" -Raw | ConvertFrom-Json
  if ($gj.game_id -ne $gid) { throw "game.json is $($gj.game_id), not $gid" }
  if ($null -eq $gj.video_rotation -or [int]$gj.video_rotation -ne 0) { throw "video_rotation is '$($gj.video_rotation)'; this chain is not built for a rotated game" }
  $src = Get-Content "$inL\sources.json" -Raw | ConvertFrom-Json
  if ($src.game_id -ne $gid -or $src.game_json_sha256 -ne $sums['game.json'] -or $src.onnx_sha256 -ne $pin -or $src.render_code_revision -ne $codeSha) { throw 'sources.json does not match the staged files or the pinned render code' }
  $half = $src.halves | Where-Object { $_.stem -eq $Stem }
  if (-not $half -or $half.clip_sha256 -ne $sums["$Stem.mp4"]) { throw "sources.json has no matching record of $Stem.mp4" }
  $meta = Get-Content "$inL\$Stem.json" -Raw | ConvertFrom-Json
  if ($meta.g_offset -ne $half.g_offset -or $meta.n_frames -ne $half.n_frames) { throw "$Stem.json differs from sources.json" }

  New-Item -ItemType HardLink -Path "$wd\$Stem.mp4" -Target "$inL\$Stem.mp4" | Out-Null
  Copy-Item "$inL\$Stem.json" "$wd\gate_clip.json"

  # load profile: GPU by nvidia-smi every 10 s; process RSS, CPU and available RAM every 10 s
  $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw', '--format=csv,noheader,nounits', '-l', '10', '-f', "$prof\gpu.csv" -WindowStyle Hidden -PassThru
  $samplerCmd = @"
`$pp = $PID
while (Get-Process -Id `$pp -ErrorAction SilentlyContinue) {
  `$ps = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { `$_.CommandLine -like '*training.gate.pinned_chain*' })
  `$rss = (`$ps | Measure-Object WorkingSetSize -Sum).Sum
  `$cpu = (`$ps | ForEach-Object { [double]`$_.UserModeTime + [double]`$_.KernelModeTime } | Measure-Object -Sum).Sum / 1e7
  `$av = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB
  "`$((Get-Date).ToString('s')),`$rss,`$cpu,`$av" | Add-Content '$prof\host.csv'
  Start-Sleep 10
}
"@
  $sampler = Start-Process powershell -ArgumentList '-NoProfile', '-EncodedCommand', ([Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($samplerCmd))) -WindowStyle Hidden -PassThru

  $t0 = Get-Date
  $log = "$prof\chain.log"
  Push-Location $code
  $ErrorActionPreference = 'Continue'
  & $py -u -m training.gate.pinned_chain --expect-onnx-sha $pin --input "$wd\$Stem.mp4" --polygon-from-game-json "$inL\game.json" `
    --detector-onnx "$inL\B.onnx" --work-dir $wd --stop-after ball_detect 2>&1 |
    ForEach-Object { $l = "$_"; Add-Content -LiteralPath $log $l; Write-Output $l }
  $chainRc = $LASTEXITCODE
  $ErrorActionPreference = 'Stop'
  Pop-Location
  $t1 = Get-Date
  if ($chainRc -ne 0) { throw "chain exit $chainRc" }
  $modeEnd = CheckMode 'end'
  Say "power mode at end: $modeEnd"
  $driver2 = ((Native { & nvidia-smi --query-gpu=driver_version --format=csv,noheader }) -join '').Trim()
  if ($driver2 -ne $driver) { throw "driver changed during the run: $driver -> $driver2" }
  $prov = Select-String -LiteralPath $log -Pattern 'ONNX session using: (.*)$' | Select-Object -Last 1
  if (-not $prov -or $prov.Matches[0].Groups[1].Value -notmatch "^\['CUDAExecutionProvider'") { throw "not on CUDA: $($prov.Line)" }
  $okSteps = (Select-String -LiteralPath $log -Pattern '^=== (\w+): ok=True' | ForEach-Object { $_.Matches[0].Groups[1].Value }) -join ','
  if ($okSteps -ne 'ball_detect') { throw "steps ok: '$okSteps'" }

  foreach ($p in $smi, $sampler) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } }
  # the samples are a record, not a guard: a missing file leaves the profile empty, never fails a made half
  $g = @(if (Test-Path "$prof\gpu.csv") { Import-Csv "$prof\gpu.csv" -Header t, util, mem, pw | Where-Object { $_.util -match '^\s*\d' } })
  $hs = @(if (Test-Path "$prof\host.csv") { Import-Csv "$prof\host.csv" -Header t, rss, cpu, av | Where-Object { $_.rss -match '^\d' } })
  $wall = ($t1 - $t0).TotalSeconds
  $cores = [Environment]::ProcessorCount
  $lastCpu = if ($hs.Count) { [double]$hs[-1].cpu } else { 0 }
  $load = [ordered]@{
    gpu_samples = $g.Count
    gpu_util_mean_pct = if ($g.Count) { [math]::Round(($g | ForEach-Object { [double]$_.util } | Measure-Object -Average).Average, 1) } else { $null }
    gpu_mem_max_mib = if ($g.Count) { ($g | ForEach-Object { [double]$_.mem } | Measure-Object -Maximum).Maximum } else { $null }
    gpu_power_mean_w = if ($g.Count) { [math]::Round(($g | Where-Object { $_.pw -match '^\s*[\d.]+\s*$' } | ForEach-Object { [double]$_.pw } | Measure-Object -Average).Average, 1) } else { $null }
    host_samples = $hs.Count
    peak_rss_gb = if ($hs.Count) { [math]::Round((($hs | ForEach-Object { [double]$_.rss } | Measure-Object -Maximum).Maximum) / 1GB, 2) } else { $null }
    mean_cpu_pct_of_machine = if ($wall -gt 0) { [math]::Round(100 * $lastCpu / $wall / $cores, 1) } else { $null }
    min_available_ram_gb = if ($hs.Count) { [math]::Round((($hs | ForEach-Object { [double]$_.av } | Measure-Object -Minimum).Minimum) / 1GB, 2) } else { $null }
    wall_s = [math]::Round($wall)
    s_per_detected_frame = [math]::Round($wall / [math]::Ceiling($half.n_frames / 4), 3)
  }

  $made = [ordered]@{}
  foreach ($n in 'field_polygon.json', 'detections.json') {
    Copy-Item "$wd\$n" "$outL\$n"
    $made[$n] = Sha "$outL\$n"
  }
  Copy-Item $log "$outL\chain.log"
  if (Test-Path "$prof\gpu.csv") { Copy-Item "$prof\gpu.csv" "$outL\load_gpu.csv" }
  if (Test-Path "$prof\host.csv") { Copy-Item "$prof\host.csv" "$outL\load_host.csv" }
  $po = [ordered]@{
    experiment = 'EXP-BALL-82 J2'; stage = 'ball_detect'
    half = $Stem; game_id = $gid; outputs = $made
    inputs = [ordered]@{
      game_json = $sums['game.json']; sources_json = $sums['sources.json']; onnx = $pin
      clip = $sums["$Stem.mp4"]; gate_clip = $sums["$Stem.json"]
      clip_segments = @($half.segments | ForEach-Object { [ordered]@{ seg = $_.seg; sha256 = $_.sha256; bytes = $_.bytes } })
      render_code_revision = $src.render_code_revision
    }
    grid = [ordered]@{ rule = 'clip frames with index % 4 == 0'; stride = 4; g_offset = $half.g_offset; n_frames = $half.n_frames; play = $half.play }
    gpu = $gpu; driver = $driver; power_mode_start = $modeStart; power_mode_end = $modeEnd
    code_sha = $codeSha
    env = [ordered]@{ versions = $v.Trim(); NVIDIA_TF32_OVERRIDE = '0'; providers = $prov.Matches[0].Groups[1].Value; machine = $env:COMPUTERNAME }
    load_profile = $load
    started = $t0.ToString('s'); finished = $t1.ToString('s')
  }
  [IO.File]::WriteAllText("$outL\produced_on.json", ($po | ConvertTo-Json -Depth 6))

  New-Item -ItemType Directory -Force $dst | Out-Null
  $files = @(Get-ChildItem $outL -File | Where-Object { $_.Name -ne 'produced_on.json' }) + @(Get-Item "$outL\produced_on.json")
  foreach ($f in $files) {
    Copy-Item $f.FullName "$dst\$($f.Name).tmp" -Force
    if ((Sha "$dst\$($f.Name).tmp") -ne (Sha $f.FullName)) { throw "push of $($f.Name) has other bytes" }
    Rename-Item "$dst\$($f.Name).tmp" $f.Name
  }
  Say "PUSHED $Stem to $dst in $([int](($t1 - $t0).TotalMinutes)) min of chain on $gpu ($($load.s_per_detected_frame) s per detected frame)"
  $rc = 0
} catch {
  Say "ABORT $Stem : $($_.Exception.Message)"
  $rc = 1
} finally {
  foreach ($p in $smi, $sampler) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } }
  Remove-Item $inL, $wd, $outL -Recurse -Force -ErrorAction SilentlyContinue
  Say "removed the local clip, work dir and outputs of $Stem (the load samples stay in $prof)"
}
exit $rc
