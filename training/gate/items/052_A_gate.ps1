# Arm A's gate chains with A's human-only selector, rebuilt the guarded way (selB_run.py rebuild
# --arm A). The selector must verify against its completion record before any chain runs.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit '4cb49fd8'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\gate_run.py"
Need-File G:\pipeline_work\test\gate\selA\selector_humanonly_A.npz
Need-File "$repo\training\gate\selB_run.py"
& $py -u "$repo\training\gate\selB_run.py" verify --arm A
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: A's selector does not verify (selB_run.py verify --arm A)"; exit 3 }
& $py -u "$gate\gate_run.py" A
Must 'A gate chains'
