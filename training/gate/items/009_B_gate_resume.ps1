# B's gate chains, resumed after the 2026-12-06 04:04 yield (Niagara, Chili), under the pinned
# gate_run: every chain records its inputs; Spencerport's halves are reused only once 008f has
# bound them (an unbound chain is exit 3).
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\models\B.onnx"
Need-File "$repo\training\gate\gate_run.py"
& $py -u "$repo\training\gate\gate_run.py" B
Must 'B gate chains'
