# EXP-BALL-79 amendment 3: arm A's human-only selector rebuilt the guarded way, before A's gate
# chains (052). GPU then CPU (about 1.7 GPU-h, as selA's first build): fresh dumps of A's
# candidates by A's own producer (eval_detector --ckpt), bound to A's checkpoint and the current
# exclusion list (the old dumps are moved aside, never reused); labels rebuilt; the window
# knockout trained on CPU with the product's size-unknown input, validated with the product
# loader, published atomically, with the completion record that 052 verifies.
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$repo\training\gate\selB_run.py"
Need-File "$repo\training\cli\selector_guard.py"
Need-File G:\pipeline_work\test\cleanlab\arms\A_heatmap\best.pt
# the checkpoint the plan names, by content
Precondition ((Get-FileHash G:\pipeline_work\test\cleanlab\arms\A_heatmap\best.pt).Hash -eq '9FDEDD300F09499DBC0EC2001FA93159591012782376871B4EEF41008242B307') "A checkpoint sha256 9fdedd30...42b307"
Need-Flags $py 'training.cli.eval_detector' '' @('--ckpt','--require-cuda','--no-hwaccel','--gt-frames-only','--also-novis','--dump-cands')
Need-Flags $py 'training.cli.kill_test_selector' '' @('--require-human-only','--allowlist','--size-unknown')
# every segment of the 12 games holds the frames game.json declares (fail-closed, exit 3;
# counted by demuxing, recounted only where a game.json or clip changed)
& $py -u "$repo\training\gate\selB_run.py" framecounts
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: segment frame counts (selB_run.py framecounts)"; exit 3 }
& $py -u "$repo\training\gate\selB_run.py" rebuild --arm A
Must 'A selector rebuild'
& $py -u "$repo\training\gate\selB_run.py" verify --arm A
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: A's rebuilt selector does not verify"; exit 3 }
