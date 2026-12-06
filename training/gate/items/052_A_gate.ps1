# Arm A's gate chains, for information only (no release PASS; DECISIONS, round-12 block,
# 2026-12-06): A_v7, then A_selA on the existing human-only selector, pinned by digest in gate_run.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$repo\training\gate\gate_run.py"
Need-File G:\pipeline_work\test\gate\selA\selector_humanonly_A.npz
Need-File "$repo\training\gate\selB_run.py"
# no selector verify: A_selA is information-only, and gate_run checks the existing selector
# against its pinned digest (SEL_A_SHA256) before any chain (DECISIONS, round-12 block)
& $py -u "$repo\training\gate\gate_run.py" A
Must 'A gate chains'
