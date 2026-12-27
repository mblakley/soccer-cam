<#
Time the Hare's way on this computer, started by hand, with nothing else needed: no network, no session, no input.

It closes nothing. It writes down the free memory and which large programs are running, and stops before doing
anything if less than the job needs is free. It then waits for a quiet processor (under 25 percent, sampled every
5 seconds, for a minute on end), 10 minutes at most, and starts anyway if there is none, saying so.

It works on what is staged in its own folder (B.onnx, person.onnx, hare\, game\ with game.json, ball_labels.jsonl and
the clips): a short pass first, which stops everything if the models are not on the wanted chip, then the timing run,
30 minutes at most for both. The way timed is b-hare2s-prev; result.txt gets the seconds of each stage, the most memory
held, and the looks a minute over every 50 looks. After them, within the same 30 minutes, a two-minute speed check of the Hare's model
alone (fp32 on the chip and on the processor, fp16 on the chip, int8 on the processor; its fp16\ and int8\ are staged
beside hare\), whose lines go into result.txt too. Once a pass has started, the staged clips and models are deleted at the end; a stop before that keeps them,
writes result-not-run-<time>.txt and can be run again. What is left: result.txt, whose last line
says "done" or "stopped because ...", and the folder result\ with the timings (progress.jsonl keeps one line for every
50 looks, so a run that was cut short still has them).

    powershell -ExecutionPolicy Bypass -File RUN.ps1
#>
param(
    [string]$Folder = $PSScriptRoot,
    [string]$Repo = 'C:\Users\markb\projects\soccer-cam-hare-branches',
    [string]$Python = "$Repo\.venv\Scripts\python.exe",
    [string]$DirectML = 'C:\Program Files\SoccerCam\_internal\runtimes\directml',
    [int]$LimitMinutes = 30,
    [int]$LoopSeconds = 1200,
    [int]$ChooseSeconds = 450,
    [double]$NeedGB = 5.5,
    [int]$QuietSeconds = 60,
    [int]$WaitQuietMinutes = 10,
    [int]$SpeedSeconds = 20,
    [switch]$AnyChip
)
$ErrorActionPreference = 'Stop'
$began = Get-Date
$said = "$Folder\result.txt"
$result = "$Folder\result"
$staged = @('B.onnx', 'person.onnx', 'hare\hare.onnx', 'hare\manifest.json', 'fp16\hare.onnx', 'int8\hare.onnx', 'game\game.json', 'game\ball_labels.jsonl')

function Speed {
    $left = [int]($LimitMinutes * 60000 - ((Get-Date) - $began).TotalMilliseconds)
    if ($left -lt (4 * $SpeedSeconds + 60) * 1000) { Say 'the speed check is left out: too little of the half hour is left'; return }
    Say "speed check of the Hare's model alone, about two minutes"
    $a = "-m training.experiments.hare.laptop_speed --fp32 `"$Folder\hare\hare.onnx`" --fp16 `"$Folder\fp16\hare.onnx`" --int8 `"$Folder\int8\hare.onnx`" --seconds $SpeedSeconds --out `"$result\speed.json`""
    $p = Start-Process $Python -ArgumentList $a -WorkingDirectory $Repo -PassThru -NoNewWindow -RedirectStandardOutput "$result\speed.log" -RedirectStandardError "$result\speed.err"
    $null = $p.Handle
    $p.PriorityClass = 'BelowNormal'
    if (-not $p.WaitForExit($left)) { & taskkill /T /F /PID $p.Id | Out-Null; $p.WaitForExit(); Say "the speed check was stopped: the $LimitMinutes minutes were up" }
    elseif ($p.ExitCode -ne 0) { Say "the speed check ended with code $($p.ExitCode): $((Get-Content "$result\speed.err" -Tail 3) -join ' | ')" }
    foreach ($line in Get-Content "$result\speed.log" -ErrorAction SilentlyContinue) { if ($line -match 'crops a second') { Say $line } }
}

function Stages {
    if (-not (Test-Path "$Folder\run\result.json")) { return }
    $r = Get-Content "$Folder\run\result.json" -Raw | ConvertFrom-Json
    $names = [ordered]@{ decode = 'decoding, a frame'; hare = 'Hare search, a look'; tiles = 'Detector B, a tile'; players = "players' search, a search"
        choose = 'chooser, a look and pass'; window = 'one-window chain, a window' }
    foreach ($k in $names.Keys) {
        if ($r.units.$k) { Say ("stage {0}: {1:n3} s ({2:n0} s over {3})" -f $names[$k], ($r.seconds.$k / $r.units.$k), $r.seconds.$k, $r.units.$k) }
    }
    Say ("looks made {0}, {1:n2} tiles a look; most memory held {2:n2} GB by the search, {3:n2} GB by the chooser" -f $r.looks, $r.tiles_a_look, $r.memory.peak_gb, $r.choose.peak_gb)
    $was = 0; $at = 0.0; $rates = @()
    foreach ($row in Get-Content "$Folder\run\progress.jsonl" | ForEach-Object { $_ | ConvertFrom-Json }) {
        if ($row.PSObject.Properties.Name -contains 'loop_s' -and $row.looks -gt $was -and $row.loop_s -gt $at) {
            $rates += '{0:n0}' -f (60 * ($row.looks - $was) / ($row.loop_s - $at)); $was = $row.looks; $at = $row.loop_s
        }
    }
    Say "looks a minute, every 50 looks in turn: $($rates -join ', ')"
}

function Say($text) {
    $line = "$((Get-Date).ToString('HH:mm:ss'))  $text"
    Write-Host $line
    Add-Content -LiteralPath $said -Value $line
}

function Running {
    $names = [ordered]@{ 'Docker Desktop' = 'Docker Desktop|com\.docker'; 'vmmem (WSL)' = '^vmmem'; 'Discord' = '^Discord'; 'OneDrive' = '^OneDrive'
        'Edge' = '^msedge$'; 'Chrome' = '^chrome$'; 'Claude' = '^claude' }
    $all = Get-Process
    foreach ($k in $names.Keys) {
        $p = @($all | Where-Object { $_.ProcessName -match $names[$k] })
        if ($p) { Say ("running: {0}, {1} processes, {2:n1} GB" -f $k, $p.Count, (($p | Measure-Object WorkingSet64 -Sum).Sum / 1GB)) }
        else { Say "not running: $k" }
    }
}

function Wait-Quiet {
    $until = (Get-Date).AddMinutes($WaitQuietMinutes)
    $since = $null
    while ((Get-Date) -lt $until) {
        $load = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        if ($load -ge 25) { $since = $null }
        elseif (-not $since) { $since = Get-Date }
        elseif (((Get-Date) - $since).TotalSeconds -ge $QuietSeconds) { Say 'the processor has been quiet'; return }
        Start-Sleep -Seconds 5
    }
    Say "the processor was never quiet for $QuietSeconds s in $WaitQuietMinutes minutes: starting anyway"
}

function Pass($name, $last, $loop, $choose) {
    $script:passed = $true
    $a = "-m training.experiments.hare.laptop_run --game-dir `"$Folder\game`" --hare `"$Folder\hare`" --b-model `"$Folder\B.onnx`" --person-model `"$Folder\person.onnx`" --first 14400 --last $last --k 2 --keep none --loop-s $loop --choose-s $choose --stop-gb 2 --out `"$Folder\$name`""
    if ($AnyChip) { $a += ' --any-chip' }
    $p = Start-Process $Python -ArgumentList $a -WorkingDirectory $Repo -PassThru -NoNewWindow -RedirectStandardOutput "$result\$name.log" -RedirectStandardError "$result\$name.err"
    $null = $p.Handle
    $p.PriorityClass = 'BelowNormal'
    $left = [int]($LimitMinutes * 60000 - ((Get-Date) - $began).TotalMilliseconds)
    if (-not $p.WaitForExit([Math]::Max($left, 1000))) {
        & taskkill /T /F /PID $p.Id | Out-Null
        $p.WaitForExit()
        $script:why = "the $LimitMinutes minutes were up in the $name pass"
    } elseif ($p.ExitCode -ne 0) {
        $tail = (Get-Content "$result\$name.err" -Tail 3) -join ' | '
        $script:why = "the $name pass ended with code $($p.ExitCode): $tail"
    }
    foreach ($f in 'progress.jsonl', 'result.json') {
        if (Test-Path "$Folder\$name\$f") { Copy-Item "$Folder\$name\$f" "$result\$name-$f" -Force }
    }
}

if (Test-Path $said) { throw "there is a result already: $said (it runs once)" }
New-Item -ItemType Directory -Force $result | Out-Null
$script:why = $null
$script:passed = $false
try {
    $os = Get-CimInstance Win32_OperatingSystem
    Say ("start; up since {0:HH:mm}; {1:n1} of {2:n1} GB free" -f $os.LastBootUpTime, ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB))
    Running
    foreach ($f in $staged) { if (-not (Test-Path "$Folder\$f")) { throw "$f is not staged" } }
    if (-not (Get-ChildItem "$Folder\game" -Filter *.mp4)) { throw 'no clip is staged' }
    if ((Get-FileHash "$Folder\B.onnx").Hash -notlike '0207B0C170C6*') { throw 'B.onnx is another model' }
    if ((Get-FileHash "$Folder\hare\hare.onnx").Hash -notlike 'A8DDA9307157*') { throw 'hare.onnx is another model' }
    $drive = (Get-Item $Folder).PSDrive
    if ($drive.Free -lt 25GB) { throw "less than 25 GB free on $($drive.Name):" }
    $free = $os.FreePhysicalMemory / 1MB
    if ($free -lt $NeedGB) { throw ("only {0:n1} GB of memory is free and {1:n1} are needed: close programs, or restart, and run it again" -f $free, $NeedGB) }
    if (-not $AnyChip) {
        if (-not (Test-Path "$DirectML\onnxruntime\__init__.py")) { throw "no DirectML runtime in $DirectML" }
        $env:SOCCERCAM_DIRECTML_RUNTIME = $DirectML
    }
    $env:PYTHONPATH = $Repo
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUNBUFFERED = '1'

    Say 'waiting for a quiet processor (10 minutes at most)'
    Wait-Quiet
    $began = Get-Date  # the half hour runs from here
    Say 'short pass (under two minutes): are all the models on the wanted chip?'
    Pass 'short' 14480 60 30
    if (-not $script:why) {
        $short = Get-Content "$Folder\short\result.json" -Raw | ConvertFrom-Json
        Say "short pass: $($short.looks) looks on $($short.provider)"
        if (-not $AnyChip -and $short.provider -ne 'DmlExecutionProvider') { $script:why = "the models ran on $($short.provider), not DirectML" }
    }
    if (-not $script:why) {
        Say 'timing run: leave the computer alone; this takes up to half an hour'
        Pass 'run' 19200 $LoopSeconds $ChooseSeconds
        Stages
        Speed
    }
} catch {
    $script:why = "$_"
} finally {
    if ($script:passed) {
        $gone = @($staged) + @(Get-ChildItem "$Folder\game" -Filter *.mp4 -ErrorAction SilentlyContinue | ForEach-Object { "game\$($_.Name)" })
        foreach ($f in $gone) { if (Test-Path "$Folder\$f") { Remove-Item -LiteralPath "$Folder\$f" } }
        Say 'the staged clips and models are deleted'
        if ($script:why) { Say "stopped because $script:why" } else { Say 'done' }
    } else {
        Say "stopped because $script:why"
        Say 'nothing was run and nothing was deleted'
        Move-Item -LiteralPath $said "$Folder\result-not-run-$((Get-Date).ToString('HHmmss')).txt"
        Remove-Item -LiteralPath $result -Recurse
    }
}
