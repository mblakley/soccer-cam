# EXP-BALL-79: B's gate-chain detections re-selected with the frozen score calibration + v7
# (ball_select + plan_camera only). Scored by gate_score as B_cal.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\B_cal\score_map.json"
Need-File "$gate\b_arm\choice.json"
Need-File "$repo\training\gate\gate_run.py"
Need-File "$repo\training\gate\b_arm.py"
& $py -u "$repo\training\gate\b_arm.py" verify
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: B arm outputs do not verify (b_arm.py verify)"; exit 3 }
& $py -u "$repo\training\gate\gate_run.py" B_cal
Must 'B_cal gate chains'
