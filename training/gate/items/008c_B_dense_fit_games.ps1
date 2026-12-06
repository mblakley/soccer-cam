# EXP-BALL-79: B dense (stride 4, the gate chains' density; amendment 7) on the active play of the two fit games, Fairport 05.30 + BU15
# 06.07, bound to B's checkpoint. Then the CPU arm choice starts as its own task (b_arm_choose) so
# the GPU goes back to B's gate chains.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\B_final\checkpoint_best_ema.pth"
Need-File "$repo\training\gate\b_arm.py"
Need-File "$repo\training\cli\selector_guard.py"
Need-Flags $py 'training.cli.clean_label_proposals' 'propose' @('--frames','--ko-guard-s','--stride','--grid-anchor','--no-tf32')
# the CPU choice runs as its own task: it must be startable now, not found disabled after the
# GPU hours (Start-ScheduledTask on a disabled task fails, and the stamp below claimed a start)
$t = Get-ScheduledTask b_arm_choose -ErrorAction SilentlyContinue
Precondition ($null -ne $t -and $t.State -eq 'Ready') "task b_arm_choose exists and is Ready (state: $($t.State))"
# and it runs THIS commit's launcher, not an older copy (round-7 review 1: the registered action
# still named gate\b_arm_choose.ps1): its one action is powershell -File on the queue's copy, whose
# bytes are the repo's item at the pinned commit
$launcher = 'G:\pipeline_work\test\gpuq\items\b_arm_choose.ps1'
$acts = @($t.Actions)
# exactly: the one action is powershell.exe with exactly these arguments (round-8 review 6: a
# substring match let a registration of b_arm_choose.ps1.old.ps1 pass while the file hashed was
# b_arm_choose.ps1); deploy registers it with these exact strings
$wantArgs = "-NoProfile -ExecutionPolicy Bypass -File $launcher"
Precondition ($acts.Count -eq 1 -and $acts[0].Execute -ceq 'powershell.exe' -and $acts[0].Arguments -ceq $wantArgs) "task b_arm_choose runs exactly powershell.exe $wantArgs (action: $($acts | % { "$($_.Execute) $($_.Arguments)" }))"
Precondition ((Test-Path $launcher) -and (Get-FileHash $launcher).Hash -eq (Get-FileHash "$repo\training\gate\items\b_arm_choose.ps1").Hash) "$launcher is the repo's b_arm_choose.ps1 at the pinned commit"
# every segment of the 12 games holds the frames game.json declares (fail-closed, exit 3;
# counted by demuxing, every time)
& $py -u "$repo\training\gate\selB_run.py" framecounts
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: segment frame counts (selB_run.py framecounts)"; exit 3 }
& $py -u "$repo\training\gate\b_arm.py" detect
Must 'b_arm detect'
$before = (Get-ScheduledTaskInfo b_arm_choose).LastRunTime
Start-ScheduledTask b_arm_choose -ErrorAction SilentlyContinue
$started = $?
Start-Sleep 15
$info = Get-ScheduledTaskInfo b_arm_choose
# started means a new run of the task, seen by the scheduler; the choice itself refuses a second
# run (b_arm.py choose: an exclusive lock, and no run once a selector is published)
if (-not $started -or $info.LastRunTime -le $before) {
  Stamp "PRECONDITION FAILED: b_arm_choose did not start (last run $($info.LastRunTime))"; exit 3
}
Stamp "started b_arm_choose (CPU) at $($info.LastRunTime)"
