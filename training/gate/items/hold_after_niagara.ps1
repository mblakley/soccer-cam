# One-shot (2026-12-06, Orchestrator GO): when B's gate chains finish Niagara, stop them before
# Chili starts, so 009a (main's ball_detect on the same GPU, byte comparison) runs in the gap;
# 009b then resumes the chains (gate_run resumes per half). Never interrupts a game mid-chain.
$g = 'G:\pipeline_work\test\gate'
$log = "$g\gate_hold_eqcheck.log"
function L($m) { Add-Content $log "[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] $m" }
L 'START waiting for CHAIN DONE B Niagara'
while ($true) {
  if (Select-String -Path "$g\gate_run.log" -Pattern 'CHAIN DONE B heat__2026\.07\.12_vs_Niagara' -Quiet) { break }
  if (-not (Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'gate_run\.py\s+B\b' })) {
    L 'ABORT gate_run B is not running and Niagara is not done; nothing to hold'
    exit 1
  }
  Start-Sleep 10
}
L 'Niagara done'
$procs = Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'gate_run\.py\s+B\b' }
foreach ($p in $procs) { & taskkill.exe /PID $p.ProcessId /T /F | Out-Null; L "stopped gate_run pid $($p.ProcessId) (tree)" }
Start-Sleep 5
foreach ($wd in Get-ChildItem "$g\chain\B" -Directory) {
  if (-not (Test-Path "$($wd.FullName)\camera_path.json") -and $wd.Name -notmatch '__setaside_') {
    $dst = "$($wd.Name)__setaside_hold_$(Get-Date -f MMdd_HHmm)"
    Rename-Item $wd.FullName $dst
    L "set aside partial $($wd.Name) -> $dst"
  }
}
L 'DONE'
