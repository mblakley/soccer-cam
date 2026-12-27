<#
Time the Hare's way on this computer, started by hand, with nothing else needed: no network, no session, no input.

It works on what is staged in its own folder (B.onnx, person.onnx, hare\, game\ with game.json, ball_labels.jsonl and
the clips): a short pass first, which stops everything if the models are not on the wanted chip, then the timing run,
30 minutes at most for both. The staged clips and models are then deleted. What is left: result.txt, whose last line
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
    [switch]$AnyChip
)
$ErrorActionPreference = 'Stop'
$began = Get-Date
$said = "$Folder\result.txt"
$result = "$Folder\result"
$staged = @('B.onnx', 'person.onnx', 'hare\hare.onnx', 'hare\manifest.json', 'game\game.json', 'game\ball_labels.jsonl')

function Say($text) {
    $line = "$((Get-Date).ToString('HH:mm:ss'))  $text"
    Write-Host $line
    Add-Content -LiteralPath $said -Value $line
}

function Pass($name, $last, $loop, $choose) {
    $a = "-m training.experiments.hare.laptop_run --game-dir `"$Folder\game`" --hare `"$Folder\hare`" --b-model `"$Folder\B.onnx`" --person-model `"$Folder\person.onnx`" --first 14400 --last $last --k 1 --keep keepc --loop-s $loop --choose-s $choose --stop-gb 2 --out `"$Folder\$name`""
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
try {
    $os = Get-CimInstance Win32_OperatingSystem
    Say ("start; up since {0:HH:mm}; {1:n1} of {2:n1} GB free" -f $os.LastBootUpTime, ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB))
    foreach ($f in $staged) { if (-not (Test-Path "$Folder\$f")) { throw "$f is not staged" } }
    if (-not (Get-ChildItem "$Folder\game" -Filter *.mp4)) { throw 'no clip is staged' }
    if ((Get-FileHash "$Folder\B.onnx").Hash -notlike '0207B0C170C6*') { throw 'B.onnx is another model' }
    if ((Get-FileHash "$Folder\hare\hare.onnx").Hash -notlike 'A8DDA9307157*') { throw 'hare.onnx is another model' }
    $drive = (Get-Item $Folder).PSDrive
    if ($drive.Free -lt 25GB) { throw "less than 25 GB free on $($drive.Name):" }
    if (-not $AnyChip) {
        if (-not (Test-Path "$DirectML\onnxruntime\__init__.py")) { throw "no DirectML runtime in $DirectML" }
        $env:SOCCERCAM_DIRECTML_RUNTIME = $DirectML
    }
    $env:PYTHONPATH = $Repo
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUNBUFFERED = '1'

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
    }
} catch {
    $script:why = "$_"
} finally {
    $gone = @($staged) + @(Get-ChildItem "$Folder\game" -Filter *.mp4 -ErrorAction SilentlyContinue | ForEach-Object { "game\$($_.Name)" })
    foreach ($f in $gone) { if (Test-Path "$Folder\$f") { Remove-Item -LiteralPath "$Folder\$f" } }
    Say 'the staged clips and models are deleted'
    if ($script:why) { Say "stopped because $script:why" } else { Say 'done' }
}
