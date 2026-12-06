# The b_arm_choose scheduled task's action (CPU): the B arm choice, folds and full fits, staged
# under b_arm\runs\<run id>; publishes the gate selector + score map and the completion record.
$env:CUDA_VISIBLE_DEVICES = ''; $env:PYTHONPATH = 'G:\pipeline_work\test\gate\repo'
cd G:\pipeline_work\test\gate\repo
& G:\pipeline_work\test\cleanlab\repo\.venv\Scripts\python.exe G:\pipeline_work\test\gate\repo\training\gate\b_arm.py choose *> G:\pipeline_work\test\gate\b_arm\choose_stdout.log

exit $LASTEXITCODE
