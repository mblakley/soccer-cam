# Deploy pipeline worker to a remote machine.
# Run from the SERVER in an elevated PowerShell prompt.
#
# Usage:
#   .\training\worker\deploy_worker.ps1 -Machine worker1 -GameUseRegister <where> -GameUseHead <sha256>
#
# -GameUseRegister: the register of game use (training/docs/HOLDOUT-POLICY.md), as the worker reaches
# it. -GameUseHead: the sha256 of its last line, from the record kept apart from it. Without them every
# task of a game is refused, so both must be given. The place is private: pass it, never write it here.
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
# Stages hash-checked files and registers any new queue tasks disabled. Existing queue tasks stay
# in place until the handover. Tasks run with Password logon under the worker account, including the
# one-shot handover, so no console session is required. The handover checks idle, stops the old
# processes, installs and verifies the new runner, and restores the prior runner if startup fails.
# -WhenIdle waits for a gap. -DryRun checks the staged files and queues without moving jobs or
# changing runner tasks; it creates the configured queues' empty dirs, leaves a staging dir, and
# registers and runs the one-shot handover task in its dry-run form. For a different legacy runner,
# specify -OldTasks, -KillMatch, -BusyDir, -BusyMatch and -HoldDir as appropriate. The deploy does
# not wake a sleeping machine.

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
    [string]$KillMatch = "",
    [string[]]$HoldDir = @(),
    [string]$ReturnTo = "",
    # PipelineWorker: where the worker finds the register of game use
    [string]$GameUseRegister = "",
    [string]$GameUseHead = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if ($Mode -eq "GateQueue") {
    if (-not $CredentialFile) { throw "-Mode GateQueue needs -CredentialFile" }
    $credential = Import-Clixml -LiteralPath $CredentialFile
    $repo = $PSScriptRoot | Split-Path | Split-Path
    $workerSource = Join-Path $PSScriptRoot "sc_worker"
    # $Root and the queue dirs are paths on the worker. Join-Path resolves the drive on this PC and
    # fails for a drive only the worker has (G:), so remote paths are joined as strings. Always add
    # the separator: [IO.Path]::Combine('G:', 'runner') is the drive-relative 'G:runner'.
    function Join-WorkerPath([string]$Base, [string]$Child) { $Base.TrimEnd('\', '/') + '\' + $Child }
    $runner = Join-WorkerPath $Root "runner"
    $stage = Join-WorkerPath $runner ("next-" + [Guid]::NewGuid().ToString("N"))
    if (-not (Test-WSMan $Machine -ErrorAction SilentlyContinue)) { throw "Worker unreachable. Recheck without waking it: $Machine" }
    $session = New-PSSession -ComputerName $Machine -Credential $credential
    try {
        $cfgText = Invoke-Command -Session $session -ScriptBlock {
            param($dir)
            Get-Content -LiteralPath (Join-Path $dir 'worker.json') -Raw -Encoding UTF8
        } -ArgumentList $runner
        $config = $cfgText | ConvertFrom-Json
        $queues = @($config.queues | Where-Object { $_ })
        if (-not $queues.Count -or @($queues | Where-Object {
            $_.name -notmatch '^[A-Za-z0-9_-]+$' -or
            $_.queue -notmatch '^(?:[A-Za-z]:[\\/]|[\\/]{2}[^\\/]+[\\/])' -or
            $_.logs -notmatch '^(?:[A-Za-z]:[\\/]|[\\/]{2}[^\\/]+[\\/])'
        }).Count) { throw "worker.json needs named queues with absolute paths" }
        if (@($queues | Group-Object name | Where-Object Count -gt 1).Count -or
            @($queues | Group-Object { [IO.Path]::GetFullPath($_.queue).TrimEnd('\', '/') } | Where-Object Count -gt 1).Count) {
            throw "worker.json queue names and paths must be unique"
        }
        $taskUser = if ($config.task.user) { $config.task.user } else { $credential.UserName }
        if ($config.task.logon -and $config.task.logon -ne "Password") { throw 'GateQueue tasks require Password logon' }
        if (($taskUser -split '\\')[-1] -ne ($credential.UserName -split '\\')[-1]) {
            throw 'Deploy with credentials for the configured task account'
        }
        if ($OldTasks.Count -and $OldTasks -match '[^A-Za-z0-9_-]') { throw 'Invalid legacy task name' }

        $queueNames = @($queues | ForEach-Object { $_.name })
        $queuePaths = @($queues | ForEach-Object { $_.queue })
        $existing = @(Invoke-Command -Session $session -ScriptBlock {
            param($Names, $Staging, $Paths, $User, $Legacy, $HasKillMatch)
            $ErrorActionPreference = 'Stop'
            $handover = Get-ScheduledTask -TaskName sc_runner_handover -ErrorAction SilentlyContinue
            if ($handover -and $handover.State -eq 'Running') { throw 'A handover is already running' }
            $found = @(foreach ($name in $Names) {
                $task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
                if (-not $task) { continue }
                if ($task.Principal.LogonType -ne 'Password' -or
                    ($task.Principal.UserId -split '\\')[-1] -ne ($User -split '\\')[-1]) {
                    throw "Use a new task name to switch the identity of '$name'"
                }
                $name
            })
            if (@($Legacy | Where-Object { $_ -notin $found }).Count -and -not $HasKillMatch) {
                throw '-KillMatch is required for a legacy runner with a different task name'
            }
            # Every check has passed. Empty queue dirs are created on a dry run too: the handover's
            # dry run reads them, and creating them moves no job and changes no task.
            foreach ($queue in $Paths) {
                foreach ($name in 'pending', 'running', 'done', 'failed') {
                    New-Item -ItemType Directory -Force -Path (Join-Path $queue $name) | Out-Null
                }
            }
            New-Item -ItemType Directory -Path $Staging | Out-Null
            $found
        } -ArgumentList $queueNames, $stage, $queuePaths, $taskUser, (@($OldTasks)), ([bool]$KillMatch))
        # Remoting tags each returned name with the computer it came from, and Windows PowerShell's
        # ConvertTo-Json then writes an object in place of the name. "$_" is the plain string.
        $existing = @($existing | ForEach-Object { "$_" })
        $old = @(@($OldTasks) + $existing | Select-Object -Unique)

        $files = @('queue_runner.ps1', 'game_detect.ps1', 'process_tree.ps1', 'handover.ps1', 'docker_up.ps1' |
            ForEach-Object { @{ local = Join-Path $workerSource $_; destination = Join-WorkerPath $runner $_; source = $_ } })
        $i = 0
        foreach ($extra in $config.extra_files) {
            if (-not [IO.Path]::IsPathRooted($extra.dst)) { throw 'extra_files needs an absolute destination' }
            $candidate = [IO.Path]::GetFullPath((Join-Path $repo $extra.src))
            if (-not $candidate.StartsWith("$repo\", [StringComparison]::OrdinalIgnoreCase)) { throw 'extra_files source must be within the repository' }
            $files += @{ local = $candidate; destination = $extra.dst; source = "extra-$i" }
            $i++
        }
        $manifest = foreach ($file in $files) {
            $hash = (Get-FileHash -LiteralPath $file.local -Algorithm SHA256).Hash
            Copy-Item -ToSession $session -LiteralPath $file.local -Destination (Join-WorkerPath $stage $file.source)
            @{ source = $file.source; destination = $file.destination; sha256 = $hash }
        }
        $plan = @{
            RunnerDir = $runner
            StageDir = $stage
            OldTasks = $old
            NewTasks = $queueNames
            BusyDir = @($queuePaths | ForEach-Object { Join-WorkerPath $_ 'running' }) + $BusyDir
            BusyMatch = $BusyMatch
            KillMatch = $KillMatch
            HoldDir = @($queuePaths | ForEach-Object { Join-WorkerPath $_ 'pending' }) + $HoldDir
            ReturnTo = $ReturnTo
            NewQueues = $queuePaths
            DryRun = [bool]$DryRun
            RequireIdle = -not [bool]$WhenIdle
        }
        $manifestJson = ConvertTo-Json -InputObject @($manifest) -Depth 4
        $planJson = ConvertTo-Json -InputObject $plan -Depth 4
        Invoke-Command -Session $session -ScriptBlock {
            param($Runner, $Stage, $Manifest, $Plan, $User, $Password, $Queues, $Exists, $Docker, $Dry)
            $ErrorActionPreference = 'Stop'
            Set-Content -LiteralPath (Join-Path $Stage 'install.json') -Value $Manifest -Encoding UTF8
            Set-Content -LiteralPath (Join-Path $Stage 'handover.json') -Value $Plan -Encoding UTF8
            $runnerFile = Join-Path $Runner 'queue_runner.ps1'
            if (-not $Dry) {
                $settings = New-ScheduledTaskSettingsSet -Disable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
                    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
                foreach ($queue in $Queues) {
                    if ($queue.name -in $Exists) { continue } # existing tasks stay untouched until the handover
                    $args = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -Name "{1}" -Queue "{2}"' -f $runnerFile, $queue.name, $queue.queue
                    Register-ScheduledTask -TaskName $queue.name -Action (New-ScheduledTaskAction -Execute powershell.exe -Argument $args) `
                        -Trigger (New-ScheduledTaskTrigger -AtStartup) -Settings $settings -RunLevel Highest -User $User -Password $Password | Out-Null
                }
                if ($Docker -and -not (Get-ScheduledTask -TaskName sc_docker_up -ErrorAction SilentlyContinue)) {
                    $dockerSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                        -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
                    $args = '-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f (Join-Path $Runner 'docker_up.ps1')
                    Register-ScheduledTask -TaskName sc_docker_up -Action (New-ScheduledTaskAction -Execute powershell.exe -Argument $args) `
                        -Settings $dockerSettings -RunLevel Highest -User $User -Password $Password | Out-Null
                }
            }
            # Password logon provides the worker's network identity even when nobody is signed in.
            # Only the location of the plan is passed to the task, never the password or command strings.
            $quotedStage = $Stage.Replace("'", "''")
            $command = @"
`$ErrorActionPreference = 'Stop'
`$stage = '$quotedStage'
`$plan = @{}
(Get-Content -LiteralPath (Join-Path `$stage 'handover.json') -Raw -Encoding UTF8 | ConvertFrom-Json).PSObject.Properties |
    ForEach-Object { `$plan[`$_.Name] = `$_.Value }
& (Join-Path `$stage 'handover.ps1') @plan
exit `$LASTEXITCODE
"@
            $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
            $action = New-ScheduledTaskAction -Execute powershell.exe -Argument "-NoProfile -ExecutionPolicy Bypass -EncodedCommand $encoded"
            $handoverTask = Get-ScheduledTask -TaskName sc_runner_handover -ErrorAction SilentlyContinue
            if ($handoverTask.State -eq 'Running') { throw 'A handover is already running' }
            $handoverSettings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 13)
            Register-ScheduledTask -TaskName sc_runner_handover -Action $action -Settings $handoverSettings `
                -RunLevel Highest -User $User -Password $Password -Force | Out-Null
            Start-ScheduledTask -TaskName sc_runner_handover
        } -ArgumentList $runner, $stage, $manifestJson, $planJson, $taskUser, $credential.GetNetworkCredential().Password,
            $queues, $existing, ([bool]$config.docker_up), ([bool]$DryRun)
        Write-Host "Handover scheduled on $Machine. Follow $runner\handover.log."
        if (-not $WhenIdle) {
            Invoke-Command -Session $session -ScriptBlock {
                $deadline = (Get-Date).AddMinutes(3)
                do {
                    Start-Sleep 2
                    $state = (Get-ScheduledTask -TaskName sc_runner_handover).State
                } while ($state -in 'Queued','Running' -and (Get-Date) -lt $deadline)
                if ($state -in 'Queued','Running') { throw 'Handover still running; inspect handover.log' }
                $result = (Get-ScheduledTaskInfo -TaskName sc_runner_handover).LastTaskResult
                if ($result -ne 0) { throw "Handover failed ($result); inspect handover.log" }
            }
        }
    } finally {
        Remove-PSSession $session
    }
    exit 0
}

if (-not $GameUseRegister -or $GameUseHead -notmatch '^[0-9a-f]{64}$') {
    throw "-Mode PipelineWorker needs -GameUseRegister and -GameUseHead"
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
set "GAME_USE_REGISTER=$GameUseRegister"
set "GAME_USE_HEAD=$GameUseHead"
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
