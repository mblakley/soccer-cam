# The b_arm_choose scheduled task's action (CPU): the B arm choice, folds and full fits, staged
# under b_arm\runs\<run id>; publishes the gate selector + score map and the completion record.
# Runs only on the pinned gate repo commit; each start keeps its own log (a refused second start
# never overwrites the first run's), preconditions included. A failed precondition exits 3.
. G:\pipeline_work\test\gpuq\items\_env.ps1
$log = "G:\pipeline_work\test\gate\b_arm\choose_stdout_$(Get-Date -Format yyyyMMdd_HHmmss).log"
Need-Commit $NEED_SHA *>> $log
Need-Commit '4cb49fd8' *>> $log  # the selector arm guards (fix/selector-arm-guards)
$env:CUDA_VISIBLE_DEVICES = ''; $env:PYTHONPATH = 'G:\pipeline_work\test\gate\repo'
cd G:\pipeline_work\test\gate\repo
& G:\pipeline_work\test\cleanlab\repo\.venv\Scripts\python.exe G:\pipeline_work\test\gate\repo\training\gate\b_arm.py choose *>> $log

exit $LASTEXITCODE
