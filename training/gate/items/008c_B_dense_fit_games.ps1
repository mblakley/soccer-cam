# EXP-BALL-79: B dense (stride 8) on the active play of the two fit games, Fairport 05.30 + BU15
# 06.07, bound to B's checkpoint. Then the CPU arm choice starts as its own task (b_arm_choose) so
# the GPU goes back to B's gate chains.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\B_final\checkpoint_best_ema.pth"
Need-File "$repo\training\gate\b_arm.py"
Need-File "$repo\training\cli\selector_guard.py"
Need-Flags $py 'training.cli.clean_label_proposals' 'propose' @('--frames','--ko-guard-s','--stride')
# every segment of the 12 games holds the frames game.json declares (fail-closed, exit 3;
# counted by demuxing, recounted only where a game.json or clip changed)
& $py -u "$repo\training\gate\selB_run.py" framecounts
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: segment frame counts (selB_run.py framecounts)"; exit 3 }
& $py -u "$repo\training\gate\b_arm.py" detect
Must 'b_arm detect'
Start-ScheduledTask b_arm_choose
Stamp 'started b_arm_choose (CPU)'
