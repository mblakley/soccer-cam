# EXP-BALL-78's primary measure: B's gate-chain detections re-selected by the human-only selector
# trained on B's candidates (ball_select + plan_camera only; no detector runs). Scored by gate_score.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\selB\selector_humanonly_B.npz"
Need-File "$gate\models\B.onnx"
Need-File "$repo\training\gate\gate_run.py"
Need-File "$repo\training\gate\b_arm.py"
& $py -u "$repo\training\gate\b_arm.py" verify
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: B arm outputs do not verify (b_arm.py verify)"; exit 3 }
& $py -u "$repo\training\gate\gate_run.py" B_selB
Must 'B_selB gate chains'
