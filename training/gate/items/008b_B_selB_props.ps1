# EXP-BALL-78/79: B's candidates on every human-labelled frame of the 12 allowlisted training games,
# dumps and human-only selector labels bound to their dumps. The selector trainings and the arm
# choice run on CPU afterwards (training/gate/b_arm.py choose).
. G:\pipeline_work\test\gpuq\items\_env.ps1
Need-Commit $NEED_SHA
Need-Commit 'fa0e45ae'  # the selector arm guards (fix/selector-arm-guards)
Need-File "$gate\B_final\checkpoint_best_ema.pth"
Need-File "$repo\training\gate\selB_run.py"
Need-File "$repo\training\cli\selector_guard.py"
Need-Flags $py 'training.cli.clean_label_proposals' 'propose' @('--frames','--weights','--tile')
Need-Flags $py 'training.cli.eval_detector' '' @('--cands-jsonl','--also-novis','--dump-cands')
Need-Flags $py 'training.cli.build_selector_labels' '' @('--human-only','--gold-weight')
Need-Flags $py 'training.cli.kill_test_selector' '' @('--require-human-only','--allowlist','--exclude-game')
& $py -u "$repo\training\gate\selB_run.py" props
Must 'B props on the training games'
