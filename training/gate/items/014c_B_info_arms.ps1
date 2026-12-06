# Information-only gate arms (DECISIONS 2026-12-05 (f)), CPU: B's detections with no learned selector
# (B_heur), then B_selB's trajectories re-planned at zoom_scale 1.0/1.1/1.2 (B_selB_z100/110/120).
# ball_select / plan_camera only; no detector runs. Scored by gate_score; none can pass.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-Commit '8e4cd22c'
Need-Flags $py 'training.cli.run_pipeline_chain' '' @('--plan-zoom-scale')
Need-File "$repo\training\gate\gate_run.py"
Need-File "$gate\models\B.onnx"
Need-File "$repo\training\gate\b_arm.py"
& $py -u "$repo\training\gate\b_arm.py" verify
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: B arm outputs do not verify (b_arm.py verify)"; exit 3 }
& $py -u "$repo\training\gate\gate_run.py" B_heur
Must 'B_heur gate chains'
& $py -u "$repo\training\gate\gate_run.py" B_selB_zoom
Must 'B_selB zoom-curve gate chains'
