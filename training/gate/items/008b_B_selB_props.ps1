# EXP-BALL-78/79: B's candidates on every human-labelled frame of the 12 allowlisted training games,
# dumps and human-only selector labels bound to their dumps. The selector trainings and the arm
# choice run on CPU afterwards (training/gate/b_arm.py choose).
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'f4fae0e4'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\B_final\checkpoint_best_ema.pth"
# the checkpoint the plan names, by content (propose re-checks it with --expect-weights-sha)
Precondition ((Get-FileHash "$gate\B_final\checkpoint_best_ema.pth").Hash -eq 'DD4B2C01F09D0CB96E673B935769ECEC846A9EE04A2CA5F83754F74697CBA839') "B checkpoint sha256 dd4b2c01...cba839"
Need-File "$repo\training\gate\selB_run.py"
Need-File "$repo\training\cli\selector_guard.py"
Need-Flags $py 'training.cli.clean_label_proposals' 'propose' @('--frames','--weights','--tile','--expect-weights-sha','--no-hwaccel')
Need-Flags $py 'training.cli.eval_detector' '' @('--cands-jsonl','--also-novis','--dump-cands')
Need-Flags $py 'training.cli.build_selector_labels' '' @('--human-only','--gold-weight')
Need-Flags $py 'training.cli.kill_test_selector' '' @('--require-human-only','--allowlist','--exclude-game')
# every segment of the 12 games holds the frames game.json declares (fail-closed, exit 3;
# counted by demuxing, recounted only where a game.json or clip changed)
& $py -u "$repo\training\gate\selB_run.py" framecounts
if ($LASTEXITCODE -ne 0) { Stamp "PRECONDITION FAILED: segment frame counts (selB_run.py framecounts)"; exit 3 }
& $py -u "$repo\training\gate\selB_run.py" props
Must 'B props on the training games'
