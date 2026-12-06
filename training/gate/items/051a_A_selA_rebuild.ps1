# EXP-BALL-79 amendment 3: arm A's human-only selector rebuilt the guarded way, before A's gate
# chains (052). CPU only: adopts A's 12 existing candidate dumps explicitly, rebuilds their label
# files against the current exclusion list and labels, trains the window knockout with the
# product's size-unknown input, validates with the product loader, publishes atomically and
# writes the completion record that 052 verifies.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'eae6a3b2'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$repo\training\gate\selB_run.py"
Need-File "$repo\training\cli\selector_guard.py"
Need-Flags $py 'training.cli.kill_test_selector' '' @('--require-human-only','--allowlist','--size-unknown')
$env:CUDA_VISIBLE_DEVICES = ''
& $py -u "$repo\training\gate\selB_run.py" rebuild --arm A
Must 'A selector rebuild'
& $py -u "$repo\training\gate\selB_run.py" verify --arm A
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: A's rebuilt selector does not verify"; exit 3 }
