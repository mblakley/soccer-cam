# guardjob_bseg.ps1 - one B segment (or calibration clip) on FORTNITE-OP, dispatched by the
# Ph1GameGuard queue. The name carries "guardjob_" so the guard kills it (and its python,
# whose --work-dir also carries "guardjob_") the moment a game takes the GPU.
#
# Window (Mark 2026-12-06), hard-fail outside it:
#   Mon-Fri 07:00-14:30: start only if the estimate ends before 14:30; killed at 14:30.
#   Sat/Sun: one job of at most 60 min, started only if the estimate fits; killed at 60 min.
# Estimate = detected frames x s/frame x 1.3, s/frame from rate.json (measured) or the
# GTX 1060 prior 2.87. A killed or failed run leaves no sidecar; its work dir is deleted
# and the segment is redone from scratch (logs are kept). An existing work dir is reused
# only when its sidecar matches this job exactly (Test-Sidecar). A real segment needs
# training_record (sha256) and push_dir in the job; it is DONE only after its detections and
# sidecar are pushed to push_dir\<name>\ with their sha256 checked.
# Exit: 0 done or skipped, 2 refused (incl. a push target holding another job's result), 3 failed,
# 4 killed at the window end, 5 push failed. The code is also written to
# D:\opstage\bif\status\<name>.exit; the queue job must name that file as "exit_file", and
# game_guard.ps1 archives the job to done\ only when it holds 0 (failed\ otherwise).
param(
  [Parameter(Mandatory)] [string] $JobFile   # JSON with the bseg_run.py arguments
)
$ErrorActionPreference = 'Stop'
$BIF = 'D:\opstage\bif'
$PY = 'C:\Python313\python.exe'
$PRIOR_S_PER_FRAME = 2.87
$SAFETY = 1.3
$job = Get-Content $JobFile -Raw | ConvertFrom-Json
$name = $job.name
# the name becomes file names under $BIF (status, exit code) and push_dir: a plain name only
if ("$name" -notmatch '^[A-Za-z0-9_.-]+$' -or "$name" -match '\.\.') { throw "job name '$name' is not a plain file name" }
$status = Join-Path $BIF "status\$name.status"
New-Item -ItemType Directory -Force (Split-Path $status) | Out-Null
function St($m) { "$([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss')) $m" | Add-Content $status }
# The dispatcher archives the job by this file: done\ only for 0. It is removed at the start,
# so a run that dies without reaching Quit (an exception, a kill) leaves none: failed\.
$exitFile = Join-Path $BIF "status\$name.exit"
Remove-Item $exitFile -Force -ErrorAction SilentlyContinue
function Quit([int]$code) { Set-Content $exitFile $code; exit $code }

# A real segment must name the detector's training record and where its result is pushed.
if ($job.mode -eq 'real') {
  if (-not $job.push_dir) { St "REFUSED real segment without push_dir"; Quit 2 }
  if ("$($job.training_record)" -notmatch '^[0-9a-f]{64}$') { St "REFUSED real segment without a training_record sha256"; Quit 2 }
}

# A result already at push_dir\<name> may be replaced only when it is this job's own: its
# sidecar passes Test-Sidecar, the same full identity a work dir is reused on. Another job's
# verified result is never deleted. A destination with detections but no sidecar is a push
# that failed part-way (the sidecar goes first), so it holds no verified result.
# Returns $null when the push may go ahead.
function Test-PushTarget {
  $dst = Join-Path $job.push_dir $name
  if (-not (Test-Path (Join-Path $dst 'sidecar.json'))) { return $null }
  $why = Test-Sidecar $dst
  if ($why) { return "$dst holds a result that is not this job's ($why)" }
  return $null
}

# A sidecar counts only when it is complete and describes THIS job (inputs, detector, grid, mode,
# code) and its detections file still has the recorded sha256. Returns $null when it does, else
# the reason it does not; a sidecar that does not is discarded and the segment redone.
function Test-Sidecar([string]$dir) {
  $side = Join-Path $dir 'sidecar.json'
  if (-not (Test-Path $side)) { return 'no sidecar' }
  try { $sc = Get-Content $side -Raw | ConvertFrom-Json } catch { return 'sidecar does not parse' }
  $pairs = [ordered]@{
    'complete'             = @("$($sc.complete)", 'True')
    'mode'                 = @("$($sc.mode)", "$($job.mode)")
    'segment'              = @("$($sc.segment)", "$($job.segment)")
    'stride'               = @("$($sc.grid.stride)", "$($job.stride)")
    'decoded frames'       = @("$($sc.input.decoded_frames)", "$($job.expect_frames)")
    'input sha256'         = @("$($sc.input.sha256)", "$($job.input_sha256)".ToLower())
    'game.json sha256'     = @("$($sc.game_json_sha256)", "$($job.game_json_sha256)".ToLower())
    'onnx sha256'          = @("$($sc.detector.onnx_sha256)", "$($job.onnx_sha256)".ToLower())
    'checkpoint sha256'    = @("$($sc.detector.checkpoint_sha256)", "$($job.ckpt_sha256)".ToLower())
    'training record'      = @("$($sc.detector.training_record_sha256)", "$($job.training_record)")
    'in detector training' = @("$($sc.detector.in_detector_training)".ToLower(), "$($job.in_detector_training)".ToLower())
    'code commit'          = @("$($sc.code.commit)", "$($job.pinned_sha)")
  }
  foreach ($k in $pairs.Keys) {
    if ($pairs[$k][0] -cne $pairs[$k][1]) { return "sidecar $k is '$($pairs[$k][0])', the job says '$($pairs[$k][1])'" }
  }
  $det = Join-Path $dir "$($sc.detections.file)"
  if (-not $sc.detections.file -or -not (Test-Path $det)) { return 'its detections file is missing' }
  if ((Get-FileHash $det -Algorithm SHA256).Hash.ToLower() -ne "$($sc.detections.sha256)") { return 'detections sha256 differs from the sidecar' }
  return $null
}

if ($job.mode -eq 'real') {
  $why = Test-PushTarget
  if ($why) { St "REFUSED push target: $why"; Quit 2 }
}

# A real segment's detections and sidecar (sidecar last) go to <push_dir>\<name>\, each copied to
# .tmp, checked by sha256, then renamed. Returns $true when both are there; the work dir is kept
# either way, so a later attempt SKIPs the detection and only re-pushes.
function Push-Result([string]$dir) {
  if ($job.mode -ne 'real') { return $true }
  try {
    $dst = Join-Path $job.push_dir $name
    New-Item -ItemType Directory -Force $dst -ErrorAction Stop | Out-Null
    $sc = Get-Content (Join-Path $dir 'sidecar.json') -Raw | ConvertFrom-Json
    # this job's earlier result goes first, sidecar before detections, so a push that fails
    # part-way never leaves an old complete pair; another job's result is never touched
    $why = Test-PushTarget
    if ($why) { St "PUSH REFUSED: $why"; return $false }
    foreach ($f in 'sidecar.json', "$($sc.detections.file)") {
      $d = Join-Path $dst $f
      if (Test-Path $d) { Remove-Item $d -Force -ErrorAction Stop; St "removed the earlier $f at $dst" }
    }
    foreach ($f in "$($sc.detections.file)", 'sidecar.json') {
      $s = Join-Path $dir $f
      $d = Join-Path $dst $f
      Copy-Item $s "$d.tmp" -Force -ErrorAction Stop
      $want = (Get-FileHash $s -Algorithm SHA256).Hash
      $got = (Get-FileHash "$d.tmp" -Algorithm SHA256).Hash
      if ($got -ne $want) { St "PUSH FAILED ${f}: copy sha256 $got, expected $want"; return $false }
      Move-Item "$d.tmp" $d -Force -ErrorAction Stop
    }
    St "PUSHED to $dst"
    return $true
  } catch {
    St "PUSH FAILED: $($_.Exception.Message)"
    return $false
  }
}

# D: floor
$dFree = (Get-PSDrive D).Free / 1GB
if ($dFree -lt 102) { St "REFUSED D: free $([math]::Round($dFree,1)) GB (< 100 GB floor + 2)"; Quit 2 }

# window + estimate
$rate = $PRIOR_S_PER_FRAME
$rf = Join-Path $BIF 'rate.json'
if (Test-Path $rf) { $rate = [double](Get-Content $rf -Raw | ConvertFrom-Json).s_per_detected_frame }
$nDet = [math]::Ceiling($job.expect_frames / $job.stride)
$estMin = $nDet * $rate * $SAFETY / 60
$now = Get-Date
$weekend = $now.DayOfWeek -in 'Saturday', 'Sunday'
if ($weekend) {
  $deadline = $now.AddMinutes(60)
  if ($estMin -gt 60) { St "REFUSED weekend: estimate $([math]::Round($estMin)) min > 60"; Quit 2 }
} else {
  $open = $now.Date.AddHours(7); $deadline = $now.Date.AddHours(14).AddMinutes(30)
  if ($now -lt $open -or $now -ge $deadline) { St "REFUSED outside weekday window 07:00-14:30"; Quit 2 }
  if ($now.AddMinutes($estMin) -gt $deadline) { St "REFUSED estimate $([math]::Round($estMin)) min ends after 14:30"; Quit 2 }
}
St "START est $([math]::Round($estMin)) min (rate $rate s/frame x $SAFETY, $nDet frames); deadline $($deadline.ToString('HH:mm'))"

$work = Join-Path $BIF "work\guardjob_$name"
if (Test-Path $work) {
  $why = Test-Sidecar $work
  if (-not $why) {
    if (-not (Push-Result $work)) { Quit 5 }
    St "SKIP already complete (its sidecar matches this job)"
    Quit 0
  }
  # a killed, failed or foreign earlier attempt (the guard's kill leaves no status line): discard it
  St "discarding $work ($why)"
  Remove-Item $work -Recurse -Force
}
$env:PYTHONPATH = $job.repo
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:PATH = "C:\Python313\Lib\site-packages\torch\lib;$env:PATH"
$log = Join-Path $BIF "logs\$name.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$argv = @("$BIF\bseg_run.py",
  '--repo', $job.repo, '--pinned-sha', $job.pinned_sha,
  '--input', $job.input, '--input-sha256', $job.input_sha256,
  '--game-json', $job.game_json, '--game-json-sha256', $job.game_json_sha256,
  '--segment', $job.segment, '--expect-frames', $job.expect_frames,
  '--onnx', $job.onnx, '--onnx-sha256', $job.onnx_sha256, '--ckpt-sha256', $job.ckpt_sha256,
  '--in-detector-training', $job.in_detector_training,
  '--work-dir', $work, '--stride', $job.stride, '--mode', $job.mode)
if ($job.training_record) { $argv += @('--training-record', $job.training_record) }
if ($job.clip_note) { $argv += @('--clip-note', $job.clip_note) }
$quoted = ($argv | ForEach-Object { if ("$_" -match '\s') { '"' + $_ + '"' } else { "$_" } }) -join ' '
$p = Start-Process -FilePath $PY -ArgumentList $quoted -RedirectStandardOutput $log `
  -RedirectStandardError "$log.err" -NoNewWindow -PassThru
# Without reading Handle now, ExitCode is $null after the process exits (PowerShell).
$null = $p.Handle
while (-not $p.HasExited) {
  if ((Get-Date) -ge $deadline) {
    & taskkill /PID $p.Id /T /F | Out-Null
    St "KILLED at window end $($deadline.ToString('HH:mm'))"
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
    Quit 4
  }
  Start-Sleep 15
}
$p.WaitForExit()
$rc = $p.ExitCode
$side = Join-Path $work 'sidecar.json'
# bseg_run.py writes the sidecar last, only on success; a missing exit code alone is not a failure.
if (-not (Test-Path $side) -or ($null -ne $rc -and $rc -ne 0)) {
  St "FAILED rc=$rc (see $log, $log.err)"
  if (Test-Path $work) { Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue }
  Quit 3
}
$why = Test-Sidecar $work
if ($why) {
  St "FAILED: the run's own sidecar does not match the job: $why"
  Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
  Quit 3
}
$sc = Get-Content $side -Raw | ConvertFrom-Json
if (-not (Push-Result $work)) { Quit 5 }
@{ s_per_detected_frame = $sc.runtime.s_per_detected_frame; from = $name; measured = $sc.runtime.started } |
  ConvertTo-Json | Set-Content $rf
St "DONE wall $($sc.runtime.wall_s) s, $($sc.runtime.s_per_detected_frame) s/frame, providers $($sc.runtime.providers -join ',')"
Quit 0
