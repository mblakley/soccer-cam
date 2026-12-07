# Starts Docker Desktop for a stack session (scheduled task sc_docker_up). A worker starts it with
# Start-ScheduledTask sc_docker_up: a process started from a remoting session dies with the session.
$env:PATH = "C:\Program Files\Docker\Docker\resources\bin;$env:PATH"
$log = 'C:\sc-worker\logs\docker_up.log'
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start" | Add-Content $log
& docker desktop start --timeout 600 *>> $log
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') rc $LASTEXITCODE" | Add-Content $log
exit $LASTEXITCODE
