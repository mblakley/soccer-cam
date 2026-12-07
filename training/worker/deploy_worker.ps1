# Deploy pipeline worker to a remote machine.
# Run from the SERVER in an elevated PowerShell prompt.
#
# Usage:
#   .\training\worker\deploy_worker.ps1 -Machine worker1
#
# What it does:
#   1. Creates directories on the remote machine
#   2. Syncs worker code via robocopy
#   3. Writes worker config + startup script
#   4. Copies ONNX model if not present
#   5. Registers a single Scheduled Task (cleans up old ones)
#   6. Starts the worker and verifies it's running
#
# Gate-queue mode: the one job runner for every GPU worker (laptop, server, gaming PC), set up by
# the box-local <Root>\runner\worker.json (never in this repository; see the header of
# training/worker/sc_worker/queue_runner.ps1 for its fields):
#   .\training\worker\deploy_worker.ps1 -Mode GateQueue -Machine <host> -CredentialFile <cred.xml> [-Root <dir>]
# It copies sc_worker/{queue_runner,game_detect,handover,docker_up}.ps1 to <Root>\runner (sha256-
# checked) plus the box's extra_files, and registers one task per worker.json queue (named after the
# queue; as task.user with a password at startup, or Interactive at that user's logon), and
# sc_docker_up when worker.json asks for it. It refuses while a job runs, unless -WhenIdle: then the
# files go to <Root>\runner\next, the new tasks are registered disabled, and a one-shot SYSTEM task
# (sc_runner_handover, handover.ps1) holds new jobs, waits for the gap, stops and disables -OldTasks,
# installs the files and starts the new runners. -OldTasks / -BusyDir / -BusyMatch / -HoldDir describe
# a different old runner (another task, queue or process) that the handover must wait for and replace.
# -DryRun (with -WhenIdle) waits and logs but changes nothing. Never wakes a sleeping machine.

param(
    [Parameter(Mandatory=$true)]
    [string]$Machine,
    [ValidateSet("PipelineWorker", "GateQueue")]
    [string]$Mode = "PipelineWorker",
    # GateQueue: an Export-Clixml'd PSCredential for the worker's account
    [string]$CredentialFile,
    [string]$Root = "C:\sc-worker",
    [switch]$WhenIdle,
    [string[]]$OldTasks = @(),
    [string[]]$BusyDir = @(),
    [string]$BusyMatch = "",
    [string[]]$HoldDir = @(),
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if ($Mode -eq "GateQueue") {
    if (-not $CredentialFile) { throw "-Mode GateQueue needs -CredentialFile" }
    $GqCred = Import-Clixml $CredentialFile
    $RepoRoot = $PSScriptRoot | Split-Path | Split-Path
    $GqSrc = Join-Path $PSScriptRoot "sc_worker"
    $GqFiles = @("queue_runner.ps1", "game_detect.ps1", "handover.ps1", "docker_up.ps1")
    if (-not (Test-WSMan $Machine -ErrorAction SilentlyContinue)) { throw "$Machine is not reachable (asleep or off?): never wake a worker; try later" }
    $S = New-PSSession -ComputerName $Machine -Credential $GqCred
    try {
        Write-Host "[1/5] Reading $Root\runner\worker.json on $Machine..."
        $cfgText = Invoke-Command -Session $S -ScriptBlock { param($R) Get-Content "$R\runner\worker.json" -Raw -ErrorAction Stop } -ArgumentList $Root
        $Cfg = $cfgText | ConvertFrom-Json
        $Queues = @($Cfg.queues)
        if (-not $Queues.Count) { throw "worker.json names no queues" }
        $TaskUser = if ($Cfg.task.user) { "$($Cfg.task.user)" } else { $GqCred.UserName }
        $Logon = if ($Cfg.task.logon) { "$($Cfg.task.logon)" } else { "Password" }
        if ($Logon -notin "Password", "Interactive") { throw "worker.json task.logon must be Password or Interactive" }
        if ($Logon -eq "Password" -and ($TaskUser -split '\\')[-1] -ne ($GqCred.UserName -split '\\')[-1]) {
            throw "task.user $TaskUser runs with a password: deploy with that account's credential file"
        }
        $Extra = @($Cfg.extra_files)   # [{src: repo-relative path, dst: absolute path on the box}]
        foreach ($q in $Queues) { Write-Host "  queue $($q.name): $($q.queue)$(if ($q.window) { ' (window)' })$(if ($q.guard) { ' (game guard)' })" }

        Write-Host "[2/5] Queues idle?"
        $busy = @(Invoke-Command -Session $S -ScriptBlock {
            param($Qs)
            foreach ($q in $Qs) {
                foreach ($d in "pending", "running", "done", "failed") { New-Item -ItemType Directory -Force -Path (Join-Path $q $d) | Out-Null }
                @(Get-ChildItem "$q\running" -Filter *.json) | ForEach-Object { $_.FullName }
            }
        } -ArgumentList (, [string[]]@($Queues | ForEach-Object { $_.queue })))
        $Switch = [bool]$WhenIdle -or $OldTasks.Count -gt 0
        if ($busy.Count -and -not $Switch) { throw "jobs are running ($($busy -join ', ')): deploy when idle, or use -WhenIdle" }

        Write-Host "[3/5] Copying files (sha256-checked)$(if ($Switch) { ' to runner\next for the handover' })..."
        $dstDir = if ($Switch) { "$Root\runner\next" } else { "$Root\runner" }
        Invoke-Command -Session $S -ScriptBlock { param($d) New-Item -ItemType Directory -Force $d | Out-Null } -ArgumentList $dstDir
        $sums = @()
        foreach ($f in $GqFiles) {
            $local = Join-Path $GqSrc $f
            $want = (Get-FileHash $local -Algorithm SHA256).Hash
            Copy-Item -ToSession $S -Path $local -Destination "$dstDir\$f" -Force
            $got = Invoke-Command -Session $S -ScriptBlock { param($p) (Get-FileHash $p -Algorithm SHA256).Hash } -ArgumentList "$dstDir\$f"
            if ($got -ne $want) { throw "$f changed in the copy ($got, expected $want)" }
            $sums += "$want $f"
            Write-Host "  $f $($want.Substring(0, 12))"
        }
        if ($Switch) { Invoke-Command -Session $S -ScriptBlock { param($p, $s) Set-Content $p $s } -ArgumentList "$dstDir\SHA256SUMS", $sums }
        foreach ($e in $Extra) {
            # job scripts the box's jobs call by absolute path; replaced now (they are read at job start)
            $local = Join-Path $RepoRoot $e.src
            $want = (Get-FileHash $local -Algorithm SHA256).Hash
            Invoke-Command -Session $S -ScriptBlock { param($p) New-Item -ItemType Directory -Force (Split-Path $p) | Out-Null } -ArgumentList $e.dst
            Copy-Item -ToSession $S -Path $local -Destination "$($e.dst).new" -Force
            $got = Invoke-Command -Session $S -ScriptBlock { param($p) $h = (Get-FileHash "$p.new" -Algorithm SHA256).Hash; Move-Item "$p.new" $p -Force; $h } -ArgumentList $e.dst
            if ($got -ne $want) { throw "$($e.dst) changed in the copy" }
            Write-Host "  $($e.dst) $($want.Substring(0, 12))"
        }

        $QMapLocal = @{}; foreach ($q in $Queues) { $QMapLocal[$q.name] = "$($q.queue)" }   # tasks name their queue explicitly
        Write-Host "[4/5] Registering $(($Queues | ForEach-Object { $_.name }) -join ', ')$(if ($Cfg.docker_up) { ' and sc_docker_up' })..."
        $since = Invoke-Command -Session $S -ScriptBlock {
            param($R, $User, $Pass, $Logon, $Names, $Docker, $Switch, $QMap)
            $ErrorActionPreference = "Stop"
            $ps = "powershell.exe"
            $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
                -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
            $since = Get-Date
            foreach ($n in $Names) {
                if (Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue) {
                    if (-not $Switch) { Stop-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue }
                    Unregister-ScheduledTask -TaskName $n -Confirm:$false
                }
                $act = New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File $R\runner\queue_runner.ps1 -Name $n -Queue `"$($QMap[$n])`""
                if ($Logon -eq "Interactive") {
                    $pr = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Highest
                    Register-ScheduledTask -TaskName $n -Action $act -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $User) `
                        -Settings $settings -Principal $pr -Description "Soccer-cam job queue runner (deploy_worker.ps1 -Mode GateQueue)" | Out-Null
                } else {
                    Register-ScheduledTask -TaskName $n -Action $act -Trigger (New-ScheduledTaskTrigger -AtStartup) `
                        -Settings $settings -RunLevel Highest -User $User -Password $Pass `
                        -Description "Soccer-cam job queue runner (deploy_worker.ps1 -Mode GateQueue)" | Out-Null
                }
                if ($Switch) { Disable-ScheduledTask -TaskName $n | Out-Null }   # the handover enables it
            }
            if ($Docker) {
                if (Get-ScheduledTask -TaskName sc_docker_up -ErrorAction SilentlyContinue) { Unregister-ScheduledTask -TaskName sc_docker_up -Confirm:$false }
                $docker = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
                Register-ScheduledTask -TaskName "sc_docker_up" `
                    -Action (New-ScheduledTaskAction -Execute $ps -Argument "-NoProfile -ExecutionPolicy Bypass -File $R\runner\docker_up.ps1") `
                    -Settings $docker -RunLevel Highest -User $User -Password $Pass `
                    -Description "Starts Docker Desktop for a stack session; never on a trigger (deploy_worker.ps1 -Mode GateQueue)" | Out-Null
            }
            if (-not $Switch) { foreach ($n in $Names) { Start-ScheduledTask -TaskName $n } }
            $since
        } -ArgumentList $Root, $TaskUser, $GqCred.GetNetworkCredential().Password, $Logon, ([string[]]@($Queues | ForEach-Object { $_.name })), [bool]$Cfg.docker_up, $Switch, $QMapLocal

        if ($Switch) {
            Write-Host "[5/5] Handover task sc_runner_handover (switches at the next gap$(if ($DryRun) { '; DRY RUN' }))..."
            $hargs = @("-RunnerDir `"$Root\runner`"")
            if ($OldTasks.Count) { $hargs += "-OldTasks " + (($OldTasks | ForEach-Object { "'$_'" }) -join ',') }
            $hargs += "-NewTasks " + (($Queues | ForEach-Object { "'$($_.name)'" }) -join ',')
            $bd = @($Queues | ForEach-Object { "$($_.queue)\running" }) + $BusyDir
            $hargs += "-BusyDir " + (($bd | ForEach-Object { "'$_'" }) -join ',')
            if ($BusyMatch) { $hargs += "-BusyMatch '$BusyMatch'" }
            $hd = @($Queues | ForEach-Object { "$($_.queue)\pending" }) + $HoldDir
            $hargs += "-HoldDir " + (($hd | ForEach-Object { "'$_'" }) -join ',')
            $hargs += "-NewQueues " + (($Queues | ForEach-Object { "'$($_.queue)'" }) -join ',')
            if ($DryRun) { $hargs += "-DryRun" }
            $cmd = "& '$Root\runner\next\handover.ps1' " + ($hargs -join ' ')
            Invoke-Command -Session $S -ScriptBlock {
                param($cmd)
                $ErrorActionPreference = "Stop"
                if (Get-ScheduledTask -TaskName sc_runner_handover -ErrorAction SilentlyContinue) { Unregister-ScheduledTask -TaskName sc_runner_handover -Confirm:$false }
                $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($cmd))
                $a = New-ScheduledTaskAction -Execute powershell.exe -Argument "-NoProfile -ExecutionPolicy Bypass -EncodedCommand $enc"
                $st = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 13)
                Register-ScheduledTask -TaskName sc_runner_handover -Action $a -Settings $st -User SYSTEM -RunLevel Highest `
                    -Description "One-shot: switch to the new queue runner at the next gap (deploy_worker.ps1 -WhenIdle)" | Out-Null
                Start-ScheduledTask -TaskName sc_runner_handover
            } -ArgumentList $cmd
            Write-Host "  started; follow $Root\runner\handover.log"
            Write-Host "  command: $cmd"
        } else {
            Write-Host "[5/5] Checking that the runners started..."
            foreach ($q in $Queues) {
                $line = $null
                foreach ($i in 1..15) {
                    Start-Sleep -Seconds 2
                    $line = Invoke-Command -Session $S -ScriptBlock {
                        param($Q, $Since)
                        Get-Content "$Q\runner.log" -ErrorAction SilentlyContinue | Where-Object {
                            $_ -match '^(\S+ \S+) runner START' -and [datetime]$Matches[1] -ge $Since.AddSeconds(-1)
                        } | Select-Object -Last 1
                    } -ArgumentList $q.queue, $since
                    if ($line) { break }
                }
                if (-not $line) { throw "$($q.name) did not log a START within 30 s: see $($q.queue)\runner.log" }
                $state = Invoke-Command -Session $S -ScriptBlock { param($n) (Get-ScheduledTask -TaskName $n).State.ToString() } -ArgumentList $q.name
                if ($state -ne "Running") { throw "$($q.name) is $state after starting" }
                Write-Host "  $($q.name): $line (task $state)"
            }
        }
    } finally {
        Remove-PSSession $S
    }
    Write-Host "Gate queue deployed to $Machine."
    exit 0
}

# ── Machine definitions ──────────────────────────────────────────────
# Customize these for your environment
$ServerIP = "your-server-ip"
$ServerShare = "\\$ServerIP\training"
$ApiUrl = "http://${ServerIP}:8643"
$RemoteUser = "training"
$RemotePass = "changeme"  # Set the remote user's password

$Machines = @{
    # Add entries for each worker machine:
    # "worker1" = @{
    #     Hostname     = "worker-hostname"
    #     IP           = "worker-ip"
    #     Capabilities = @("tile", "label", "train")
    #     GPU          = "RTX 4070"
    # }
}

$Config = $Machines[$Machine]
$RemoteHost = if ($Config.IP) { $Config.IP } else { $Config.Hostname }
$RemoteHostname = $Config.Hostname
$ProjectDir = $PSScriptRoot | Split-Path | Split-Path  # repo root
$RemoteBase = "C:\soccer-cam-label"
$RemoteProjDir = "$RemoteBase\project"

$Cred = New-Object PSCredential($RemoteUser, (ConvertTo-SecureString $RemotePass -AsPlainText -Force))

Write-Host "Deploying worker to $RemoteHostname ($Machine) at $RemoteHost..."
Write-Host "  Capabilities: $($Config.Capabilities -join ', ')"
Write-Host "  GPU: $($Config.GPU)"

# ── 1. Create directories ────────────────────────────────────────────
Write-Host "`n[1/6] Creating directories on $RemoteHostname..."
Invoke-Command -ComputerName $RemoteHost -Credential $Cred -ScriptBlock {
    param($Base)
    @("$Base\project", "$Base\work", "$Base\models", "$Base\logs") | ForEach-Object {
        New-Item -ItemType Directory -Force -Path $_ | Out-Null
    }
    Write-Output "  Directories ready"

    # Ensure required pip packages are installed in system Python
    $PythonExe = "C:\Python313\python.exe"
    if (Test-Path $PythonExe) {
        $installed = & $PythonExe -m pip list --format=columns 2>&1
        $missing = @()
        foreach ($pkg in @("httpx", "psutil")) {
            if ($installed -notmatch $pkg) { $missing += $pkg }
        }
        if ($missing.Count -gt 0) {
            Write-Output "  Installing missing packages: $($missing -join ', ')"
            & $PythonExe -m pip install @missing --quiet 2>&1 | Out-Null
        } else {
            Write-Output "  Python packages OK"
        }
    }
} -ArgumentList $RemoteBase

# ── 2. Sync worker code ──────────────────────────────────────────────
Write-Host "`n[2/6] Syncing worker code..."

$Session = New-PSSession -ComputerName $RemoteHost -Credential $Cred

# Ensure remote directory structure exists
Invoke-Command -Session $Session -ScriptBlock {
    param($ProjDir)
    @(
        "$ProjDir\training\worker",
        "$ProjDir\training\tasks",
        "$ProjDir\training\pipeline",
        "$ProjDir\training\data_prep",
        "$ProjDir\training\inference",
        "$ProjDir\training\distributed",
        "$ProjDir\training\flywheel"
    ) | ForEach-Object { New-Item -ItemType Directory -Force -Path $_ | Out-Null }
} -ArgumentList $RemoteProjDir

# Copy all .py and .toml files from training/ subpackages
$CopyDirs = @("worker", "tasks", "pipeline", "data_prep", "inference", "distributed", "flywheel")
$FileCount = 0
foreach ($SubDir in $CopyDirs) {
    $LocalDir = "$ProjectDir\training\$SubDir"
    if (-not (Test-Path $LocalDir)) { continue }
    Get-ChildItem $LocalDir -Filter "*.py" | ForEach-Object {
        Copy-Item -ToSession $Session -Path $_.FullName -Destination "$RemoteProjDir\training\$SubDir\$($_.Name)" -Force
        $FileCount++
    }
    Get-ChildItem $LocalDir -Filter "*.toml" -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -ToSession $Session -Path $_.FullName -Destination "$RemoteProjDir\training\$SubDir\$($_.Name)" -Force
        $FileCount++
    }
}
# Copy training/__init__.py
Copy-Item -ToSession $Session -Path "$ProjectDir\training\__init__.py" -Destination "$RemoteProjDir\training\__init__.py" -Force
$FileCount++
# Copy pyproject.toml
Copy-Item -ToSession $Session -Path "$ProjectDir\pyproject.toml" -Destination "$RemoteProjDir\pyproject.toml" -Force
$FileCount++

Remove-PSSession $Session
Write-Host "  Synced $FileCount files"

# ── 3. Write worker config + startup script ──────────────────────────
Write-Host "`n[3/6] Writing worker config..."
$Capabilities = ($Config.Capabilities | ForEach-Object { "`"$_`"" }) -join ", "

# Generate config locally, then copy via PS session.
# TOML single-quoted strings are literal (no escape processing), which is
# critical for the server_share UNC path (\\server\share).
$TempConfig = [System.IO.Path]::GetTempFileName()
# Build the content line-by-line to avoid PowerShell mangling backslashes
# Use single-quoted strings where PowerShell would mangle backslashes
$ShareLine = 'server_share = ' + "'" + '\' + '\' + $ServerIP + '\training' + "'"
$Lines = @(
    "[worker]",
    "hostname = `"$RemoteHostname`"",
    "capabilities = [$Capabilities]",
    "api_url = `"$ApiUrl`"",
    $ShareLine,
    "local_work_dir = `"C:/soccer-cam-label/work`"",
    "local_models_dir = `"C:/soccer-cam-label/models`"",
    "",
    "[resources]",
    "max_gpu_temp = 85",
    "min_disk_free_gb = 20",
    "gpu_device = 0",
    'idle_games = ["FortniteClient-Win64-Shipping", "RobloxPlayerBeta", "RocketLeague"]',
    "cuda_path = `"C:/Python313/Lib/site-packages/torch/lib`"",
    "",
    "[heartbeat]",
    "interval = 30",
    "",
    "[logging]",
    "log_dir = `"C:/soccer-cam-label/logs`""
)
[System.IO.File]::WriteAllLines($TempConfig, $Lines)
$CfgSession = New-PSSession -ComputerName $RemoteHost -Credential $Cred
Copy-Item -ToSession $CfgSession -Path $TempConfig -Destination "$RemoteProjDir\worker_config.toml" -Force
Remove-PSSession $CfgSession
Remove-Item $TempConfig
Write-Host "  Config written: capabilities=[$Capabilities]"

# Write startup bat — single source of truth for env setup.
# This is the ONLY bat file the scheduled task runs.
$BatContent = @"
@echo off
REM Auto-generated by deploy_worker.ps1 -- do not hand-edit.
set PATH=C:\Python313\Lib\site-packages\torch\lib;%PATH%
set PYTHONPATH=C:\soccer-cam-label\project
cd /d C:\soccer-cam-label\project

REM Ensure SMB share is mounted (idempotent, suppresses errors if already mapped)
net use \\$ServerIP\training /user:$RemoteUser $RemotePass /persistent:yes >nul 2>&1

C:\Python313\python.exe -u -m training.worker run --config worker_config.toml
"@
Invoke-Command -ComputerName $RemoteHost -Credential $Cred -ScriptBlock {
    param($ProjDir, $Content)
    Set-Content -Path "$ProjDir\start_pipeline_worker.bat" -Value $Content -Encoding ASCII
} -ArgumentList $RemoteProjDir, $BatContent
Write-Host "  Startup script written"

# ── 4. Copy ONNX model if needed ─────────────────────────────────────
Write-Host "`n[4/6] Checking ONNX model..."
$ModelSrc = "F:\test\***REDACTED***\model.onnx"
$NeedsModel = Invoke-Command -ComputerName $RemoteHost -Credential $Cred -ScriptBlock {
    -not (Test-Path "C:\soccer-cam-label\models\model.onnx")
}
if ($NeedsModel) {
    if (Test-Path $ModelSrc) {
        Write-Host "  Copying ONNX model via PS session..."
        $ModelSession = New-PSSession -ComputerName $RemoteHost -Credential $Cred
        Copy-Item -ToSession $ModelSession -Path $ModelSrc -Destination "C:\soccer-cam-label\models\model.onnx" -Force
        Remove-PSSession $ModelSession
        Write-Host "  Model copied"
    } else {
        Write-Warning "  ONNX model not found at $ModelSrc"
    }
} else {
    Write-Host "  Model already present"
}

# ── 5. Register scheduled task ────────────────────────────────────────
Write-Host "`n[5/6] Registering scheduled task on $RemoteHostname..."
Invoke-Command -ComputerName $RemoteHost -Credential $Cred -ScriptBlock {
    param($ProjDir)

    # Clean up ALL old worker tasks — one canonical task only
    @("PipelineWorker", "LaptopWorker", "GPUWorker") | ForEach-Object {
        Unregister-ScheduledTask -TaskName $_ -Confirm:$false -ErrorAction SilentlyContinue
    }

    $Action = New-ScheduledTaskAction `
        -Execute "$ProjDir\start_pipeline_worker.bat" `
        -WorkingDirectory $ProjDir

    $Trigger = New-ScheduledTaskTrigger -AtLogon
    $Settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -RestartInterval (New-TimeSpan -Minutes 2) `
        -RestartCount 999 `
        -StartWhenAvailable `
        -ExecutionTimeLimit (New-TimeSpan -Days 365)

    Register-ScheduledTask `
        -TaskName "PipelineWorker" `
        -Action $Action `
        -Trigger $Trigger `
        -Settings $Settings `
        -Description "Soccer-cam pipeline worker (auto-deployed)" `
        -RunLevel Highest `
        -User "training" `
        -Password $RemotePass

    Start-ScheduledTask -TaskName "PipelineWorker"
    Write-Output "  Task registered and started"
} -ArgumentList $RemoteProjDir

# ── 6. Verify ─────────────────────────────────────────────────────────
Write-Host "`n[6/6] Verifying worker started..."
Start-Sleep -Seconds 8

Invoke-Command -ComputerName $RemoteHost -Credential $Cred -ScriptBlock {
    param($Base)

    $procs = Get-Process python* -ErrorAction SilentlyContinue
    if ($procs) {
        Write-Output "  Python process running (PID: $($procs[0].Id))"
    } else {
        Write-Warning "  No Python process found!"
    }

    $logFile = "$Base\logs\worker.log"
    if (Test-Path $logFile) {
        $lines = Get-Content $logFile -Tail 5
        Write-Output "  Recent log:"
        $lines | ForEach-Object { Write-Output "    $_" }
    }

    $task = Get-ScheduledTask -TaskName "PipelineWorker" -ErrorAction SilentlyContinue
    Write-Output "  Task state: $($task.State)"
} -ArgumentList $RemoteBase

Write-Host "`nDeploy complete!"
Write-Host "Monitor: uv run python -m training.pipeline status"
