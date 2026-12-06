# EXP-BALL-79 amendment 6: bind B's gate chains made before chain records existed (Spencerport's two
# halves, run by 010 under e30c64a0), by evidence and a 50-frame re-detection on the GPU, or refuse
# them (exit 3: they are re-run). Must run before 009, whose gate_run refuses an unbound chain.
# Snapshots: the one taken 2026-12-06 03:57 before any comparison, and one taken at deploy.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\models\B.onnx"
Need-File "$gate\models\B_export\rfdetr-small.onnx"
Need-File "$repo\training\gate\gate_run.py"
$s1 = "$gate\bundles\legacy_B_inputs_20261206_035711.json"
Need-File $s1
$later = @(Get-ChildItem "$gate\bundles" -Filter 'legacy_B_inputs_*.json' | Where-Object { $_.FullName -ne $s1 } | Sort-Object Name)
Precondition ($later.Count -eq 1) "exactly one later snapshot (taken at deploy) beside $s1"
& $py -u "$repo\training\gate\gate_run.py" bind-legacy B $s1 $later[0].FullName
Must 'B legacy chains bound (evidence+resample)'
