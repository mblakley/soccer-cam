# FORTNITE-OP game guard + job dispatcher.
#
# Policy (Mark, 2026-07-17): the server is the slow-but-reliable box (data-local
# dumps/builds + precision runs); FORTNITE-OP is the fast-but-sporadic box that
# HARVESTS its own idle windows. This guard both yields to games AND drains a
# job queue whenever the machine is game-free:
#
#   \\192.168.86.152\training\deploy\queue\pending\*.json   (FIFO by file time)
#     {"desc": "...", "cmd": "...", "resume_cmd": "..."}   (resume_cmd optional
#     — on game preemption the job goes BACK to pending with cmd=resume_cmd)
#   ...\queue\running\   ...\queue\done\   (claim = atomic move to running\)
#
# Yield: training procs are KILLED on game start (suspend would pin their VRAM), each with its
# whole process tree; the interrupted job returns to pending as its resume form. Resume/dispatch
# happens after RESUME_AFTER_MIN game-free minutes. A job whose exit_file holds "75 <time>"
# (guardjob_run.ps1: paused at the window end) also returns to pending, not before <time>.
$ErrorActionPreference = 'Continue'
$DIR = 'D:\ph1'
$QUEUE = '\\192.168.86.152\training\deploy\queue'
$GAMES = @(
  'FortniteClient-Win64-Shipping', 'RobloxPlayerBeta', 'RocketLeague',
  'EasyAntiCheat_EOS', 'VALORANT-Win64-Shipping', 'Overwatch'
)
$GAME_DIRS = @('\Epic Games\', '\steamapps\', '\Riot Games\')
# Launcher / background helper processes that live UNDER the game dirs but are NOT
# gameplay — they idle in the tray and would falsely trip the path rule (Mark
# 2026-07-21: EpicWebHelper). Matched by ProcessName prefix; excluded before a
# process can count as a game. An actual game (FortniteClient..., anticheat) is
# still caught by $GAMES / the path rule.
$GAME_EXCLUDE = @(
  'EpicWebHelper', 'EpicGamesLauncher', 'EpicOnlineServices',
  'SocialClubHelper', 'steamwebhelper', 'Steam', 'RiotClientServices',
  # overlays resident on the GPU all day (2026-12-06): EOSOverlayRenderer starts with the
  # Epic launcher at logon and blocked every weekday window since 2026-10; CrosshairX is a
  # crosshair overlay. Real play is still caught by FortniteClient / the game list.
  'EOSOverlayRenderer', 'CrosshairX'
)
$TRAIN_MATCH = 'ph1_train_launcher|train_v4_heatmap|guardjob_'
$POLL_S = 20
$RESUME_AFTER_MIN = 5
# Requeue cooldown: a job a game preempted waits REQUEUE_COOLDOWN_MIN x (times preempted), at most
# REQUEUE_COOLDOWN_MAX_MIN, before it is dispatched again, so an on/off game session does not
# restart it from scratch every few minutes; after MAX_REQUEUES preemptions it goes to failed\.
$REQUEUE_COOLDOWN_MIN = 15
$REQUEUE_COOLDOWN_MAX_MIN = 60
$MAX_REQUEUES = 6

function Log($m) {
  $line = "$([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss')) $m"
  Add-Content "$DIR\guard.log" $line
  $line | Set-Content "$DIR\guard.status"
}
function Ntfy($title, $body) {
  # The topic is a secret: it lives only in D:\ph1\ntfy_topic.txt on the box. No file, no alerts.
  $topic = (Get-Content "$DIR\ntfy_topic.txt" -ErrorAction SilentlyContinue | Select-Object -First 1)
  if (-not $topic) { return }
  try {
    Invoke-RestMethod -Uri "https://ntfy.sh/$($topic.Trim())" -Method Post `
      -Body $body -Headers @{Title = $title; Tags = 'robot' } -TimeoutSec 20 | Out-Null
  } catch {}
}
$IDLE_GATE_MIN = 3  # console input idle beyond this = nobody is playing, period

function Get-ConsoleIdleMinutes {
  # Human-presence signal (guard v7): the Ph1PresenceBeacon task runs
  # GetLastInputInfo INSIDE the interactive session and writes
  # "timestamp|idle_seconds" to console_idle.txt every 15 s. (quser's IDLE TIME
  # reads 'none' permanently for this console session — v6's gate never fired
  # and a zombie Roblox wake killed training on 2026-07-19 16:49.)
  # Beacon file stale/missing (logged-out OR beacon DIED) -> FAIL SAFE = present
  # (return 0). A dead beacon must NOT read as idle: on 2026-07-21 the beacon
  # died, the guard read 9999 (idle), and kept training while a live Fortnite
  # session ran -> GPU contention, the exact combined-load risk that crashed the
  # box. This gate is now only consulted for OFF-GPU game procs (a game on the
  # GPU yields unconditionally, above), so 0 here just means "err toward pausing
  # training for an off-GPU client" — safe. Resurrection is the loop's watchdog.
  try {
    $line = Get-Content 'D:\ph1\console_idle.txt' -ErrorAction Stop | Select-Object -First 1
    $parts = $line -split '\|'
    $age = ([DateTime]::Now - [DateTime]::ParseExact($parts[0], 'yyyy-MM-dd HH:mm:ss', $null)).TotalSeconds
    if ($age -gt 120) { return 0 }
    return [int]([int]$parts[1] / 60)
  } catch { return 0 }
}
function Watch-Beacon {
  # Keep the presence beacon alive independent of game state: if its heartbeat
  # file is stale/missing, (re)start the task. Runs every poll so a beacon that
  # dies during a gameless stretch is resurrected within ~1 poll — the beacon
  # dying and nothing bringing it back is what blinded the guard on 2026-07-21.
  try {
    $line = Get-Content 'D:\ph1\console_idle.txt' -ErrorAction Stop | Select-Object -First 1
    $age = ([DateTime]::Now - [DateTime]::ParseExact(($line -split '\|')[0], 'yyyy-MM-dd HH:mm:ss', $null)).TotalSeconds
    if ($age -gt 90) { Start-ScheduledTask -TaskName Ph1PresenceBeacon -ErrorAction Ignore; Log "beacon stale ${age}s - restarted" }
  } catch { Start-ScheduledTask -TaskName Ph1PresenceBeacon -ErrorAction Ignore }
}

$script:cpuSeen = @{}
$script:actStreak = @{}
function Test-Active($p) {
  # A game blocks only when ACTIVE: an abandoned background client (Roblox at
  # 0.1% CPU) must not stall the queue all night. CPU delta per poll is the
  # criterion — unlike GPU util it stays valid while training pins the GPU at
  # 99%. Returns: 'new' (first sighting — a just-launched game, act NOW),
  # 'sustained' (active 2+ consecutive polls — really being played), 'blip'
  # (one active poll from a long-lived process — an idle client's ad/telemetry
  # spike; ignore, it reset the cooldown every ~4 min all evening on 2026-07-18
  # and starved the queue for 5 hours), or $false (idle).
  $key = $p.Id
  $now = try { $p.CPU } catch { return 'new' }
  $prev = $script:cpuSeen[$key]
  $script:cpuSeen[$key] = $now
  if ($null -eq $prev) { $script:actStreak[$key] = 0; return 'new' }
  if (($now - $prev) -gt 1.0) {  # >1 cpu-second per 20s poll
    $n = 1 + [int]$script:actStreak[$key]
    $script:actStreak[$key] = $n
    if ($n -ge 2) { return 'sustained' } else { return 'blip' }
  }
  $script:actStreak[$key] = 0
  return $false
}
function Update-TrayIdle {
  # Roblox started with --launch-to-tray idles in the tray all day holding a GPU context at ~1% GPU
  # (Mark 2026-12-06: "Teach the guard tray mode"). Such a process does not count as a game while
  # it is quiet: < 5 cpu-seconds per poll (a tray idles ~1/poll; real play is far higher). First
  # sighting counts as busy (conservative). Any other Roblox process (a launched game) is unaffected.
  $script:trayIdle = @()
  $tray = Get-CimInstance Win32_Process -Filter "Name='RobloxPlayerBeta.exe'" -ErrorAction Ignore |
    Where-Object { $_.CommandLine -match '--launch-to-tray' -and $_.CommandLine -notmatch 'roblox-player:|placeId|-t ' }
  foreach ($t in $tray) {
    $p = Get-Process -Id $t.ProcessId -ErrorAction Ignore
    if (-not $p) { continue }
    $now = try { $p.CPU } catch { $null }
    $prev = $script:trayCpu[$t.ProcessId]
    $script:trayCpu[$t.ProcessId] = $now
    if ($null -ne $now -and $null -ne $prev -and ($now - $prev) -lt 5.0) { $script:trayIdle += $t.ProcessId }
  }
}
function Is-Excluded($name) {
  foreach ($x in $GAME_EXCLUDE) { if ($name -like "$x*") { return $true } }
  return $false
}
function Get-GpuPids {
  # PIDs that own a GPU context RIGHT NOW, from nvidia-smi's process table
  # (compute 'C', graphics 'G', or 'C+G'). This is the PHYSICAL hazard signal:
  # a process here is on the GPU regardless of its CPU use. Robust to the
  # GI/CI columns being present or absent — anchors on the Type token.
  $pids = @()
  $out = & nvidia-smi 2>$null
  foreach ($ln in $out) {
    if ($ln -match '\s(\d+)\s+(C\+G|C|G)\s') { $pids += [int]$matches[1] }
  }
  return $pids
}
function Get-GameOnGpu {
  # Name of any (non-excluded) GAME process that currently holds the GPU, else
  # $null. This OVERRIDES the console-idle gate: a game sharing the GPU is the
  # exact combined-load that crashes this box, so training must yield to it no
  # matter what the presence beacon says (a stale beacon trained through a live
  # Fortnite session on 2026-07-21). Catches games even at low CPU (menu /
  # controller play) that Detect-Game's CPU test would miss.
  $gpuPids = Get-GpuPids
  if (-not $gpuPids) { return $null }
  $procs = Get-Process -ErrorAction Ignore | Where-Object { -not (Is-Excluded $_.ProcessName) }
  foreach ($p in $procs) {
    if ($gpuPids -notcontains $p.Id) { continue }
    if ($script:trayIdle -contains $p.Id) { continue }
    foreach ($g in $GAMES) { if ($p.ProcessName -like "$g*") { return $p.ProcessName } }
    $path = try { $p.Path } catch { $null }
    if ($path) { foreach ($d in $GAME_DIRS) { if ($path -like "*$d*") { return $p.ProcessName } } }
  }
  return $null
}
function Detect-Game {
  # returns $null or @{Name=..; Kind='new'|'sustained'|'blip'}; a hard hit
  # (new/sustained) returns immediately, a blip only if nothing harder shows
  $blip = $null
  $procs = Get-Process -ErrorAction Ignore | Where-Object { -not (Is-Excluded $_.ProcessName) -and ($script:trayIdle -notcontains $_.Id) }
  foreach ($p in $procs) {
    foreach ($g in $GAMES) {
      if ($p.ProcessName -like "$g*") {
        $a = Test-Active $p
        if ($a -eq 'new' -or $a -eq 'sustained') { return @{Name = $p.ProcessName; Kind = $a } }
        if ($a -eq 'blip' -and -not $blip) { $blip = @{Name = $p.ProcessName; Kind = 'blip' } }
      }
    }
  }
  foreach ($p in ($procs | Where-Object { $_.WorkingSet64 -gt 500MB })) {
    $path = try { $p.Path } catch { $null }
    if ($path) {
      foreach ($d in $GAME_DIRS) {
        if ($path -like "*$d*") {
          $a = Test-Active $p
          if ($a -eq 'new' -or $a -eq 'sustained') { return @{Name = $p.ProcessName; Kind = $a } }
          if ($a -eq 'blip' -and -not $blip) { $blip = @{Name = $p.ProcessName; Kind = 'blip' } }
        }
      }
    }
  }
  return $blip
}
# An exit_file may only be a <name>.exit under D:\opstage\bif\status\ or D:\opstage\gpuq\status\
# (the dispatcher deletes it before launch, so it must never name anything else, such as a result)
function Test-ExitFilePath([string]$p) {
  return $p -match '^D:\\opstage\\(bif|gpuq)\\status\\[A-Za-z0-9_.-]+\.exit$' -and $p -notmatch '\.\.'
}
# A job whose wrapper must name an exit_file (it is archived by its exit code)
$EXIT_FILE_JOBS = 'guardjob_bseg|guardjob_run'
# Exit code 75 in an exit_file = "paused, resume later" (guardjob_run.ps1 at the window end or
# outside it): "75 <ISO time>" puts the job back in pending, not before that time.
$RESUME_CODE = '75'

# 'done', or why the job did not succeed, from the exit_file its JSON names (see the dispatcher).
# An unreadable claim is never 'done'.
function Get-JobOutcome([string]$claimPath) {
  $j = $null
  try { $j = Get-Content $claimPath -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop } catch { return 'job file unreadable' }
  if (-not $j) { return 'job file unreadable' }
  if (-not $j.exit_file) { return 'done' }
  if (-not (Test-ExitFilePath "$($j.exit_file)")) { return "exit_file $($j.exit_file) is not a status\*.exit path" }
  if (-not (Test-Path $j.exit_file)) { return 'no exit code recorded' }
  $code = "$(Get-Content $j.exit_file -Raw -ErrorAction Ignore)".Trim()
  if ($code -eq '0') { return 'done' }
  if (($code -split '\s+')[0] -eq $RESUME_CODE) { return "resume $code" }
  return "exit $code"
}

function Get-Trainers {
  Get-CimInstance Win32_Process -ErrorAction Ignore | Where-Object {
    ($_.Name -like 'python*' -and $_.CommandLine -match $TRAIN_MATCH) -or
    ($_.Name -match 'powershell' -and $_.CommandLine -match 'ph1_chain|ph1_resume_chain|guardjob_')
  }
}

function Stop-Tree([int]$procId) {
  # the job's whole process tree: a wrapper's python child must not outlive it on the GPU
  & taskkill.exe /PID $procId /T /F 2>&1 | Out-Null
  Stop-Process -Id $procId -Force -ErrorAction Ignore
}

Log 'guard+dispatcher started'
# On 2026-12-07 the guard started at logon (06:50), spun one core and logged nothing for 37 min
# (no dispatch, no yield) until restarted; the queue share was the suspect. Wait for the share
# with a log line per poll instead of creating directories on a share that is not there yet.
while (-not (Test-Path "$QUEUE\pending")) {
  Log "queue share $QUEUE not reachable yet; waiting"
  Start-Sleep $POLL_S
}
foreach ($d in 'running', 'done', 'failed') {
  if (-not (Test-Path "$QUEUE\$d")) { New-Item -ItemType Directory -Path "$QUEUE\$d" -ErrorAction Ignore | Out-Null }
}
$lastGameSeen = [DateTime]::MinValue
$activeJob = $null  # path of the running\<job>.json this box claimed

# adopt an orphaned claim from a previous guard incarnation (crash/reboot): a job still running
# from it is stopped (nobody would archive or yield it), the claim goes back to pending
$orphan = Get-ChildItem "$QUEUE\running\*.fortnite-op.json" -ErrorAction Ignore | Select-Object -First 1
$stale = @(Get-Trainers)
if ($stale.Count) {
  foreach ($t in $stale) { Stop-Tree $t.ProcessId }
  Log "stopped $($stale.Count) job process(es) left by a previous guard"
}
if ($orphan) {
  Move-Item $orphan.FullName "$QUEUE\pending\$($orphan.Name -replace '\.fortnite-op', '')" -Force
  Log "requeued orphaned job $($orphan.Name)"
}

$script:trayCpu = @{}
$script:trayIdle = @()
while ($true) {
  Watch-Beacon
  Update-TrayIdle
  $det = Detect-Game
  $game = $null
  # PRIMARY, PHYSICAL SAFETY SIGNAL first: is any game actually on the GPU?
  # GPU contention is what crashes this box, so a game holding the GPU ALWAYS
  # forces a yield — the console-idle gate can never override it. (Trusting the
  # idle gate over the GPU is exactly what trained through a live Fortnite
  # session and crashed the box 2026-07-21.) The idle gate below now only
  # decides OFF-GPU game procs — launchers / background updaters that cannot
  # contend for the GPU no matter how much CPU they burn.
  $gpuGame = Get-GameOnGpu
  if ($gpuGame) {
    $game = $gpuGame
  } elseif ($det -and $det.Kind -eq 'blip') {
    Log "game blip ($($det.Name)) ignored - needs 2 consecutive active polls"
  } elseif ($det) {
    # sustained game CPU but NOT on the GPU + idle console = unattended client
    # (update/telemetry), not play — safe to keep training (no GPU contention).
    $idleMin = Get-ConsoleIdleMinutes
    if ($idleMin -ge $IDLE_GATE_MIN) {
      Log "game proc active ($($det.Name)) off-GPU, console idle ${idleMin}m - unattended client, ignoring"
    } else {
      $game = $det.Name
    }
  }
  $trainers = @(Get-Trainers)
  if ($game) {
    $lastGameSeen = [DateTime]::Now
    if ($trainers.Count -gt 0) {
      foreach ($t in $trainers) { Stop-Tree $t.ProcessId }
      Log "PAUSED for $game (killed $($trainers.Count))"
      if ($activeJob -and (Test-Path $activeJob)) {
        # return the job to pending in its RESUME form
        $j = Get-Content $activeJob -Raw | ConvertFrom-Json
        if ($j.resume_cmd) { $j.cmd = $j.resume_cmd }
        $name = (Split-Path $activeJob -Leaf) -replace '\.fortnite-op', ''
        $n = 1 + [int]$j.requeues
        $wait = [math]::Min($REQUEUE_COOLDOWN_MIN * $n, $REQUEUE_COOLDOWN_MAX_MIN)
        $j | Add-Member -NotePropertyName requeues -NotePropertyValue $n -Force
        $j | Add-Member -NotePropertyName not_before -NotePropertyValue ([DateTime]::Now.AddMinutes($wait).ToString('o')) -Force
        if ($n -ge $MAX_REQUEUES) {
          New-Item -ItemType Directory -Force -Path "$QUEUE\failed" -ErrorAction Ignore | Out-Null
          $j | ConvertTo-Json | Set-Content "$QUEUE\failed\$name"
          Remove-Item $activeJob -Force -ErrorAction Ignore
          Log "preempted $n times: $name -> failed\"
          Ntfy 'queue job FAILED' "FORTNITE-OP: $($j.desc) preempted $n times - moved to failed\"
        } else {
          $j | ConvertTo-Json | Set-Content "$QUEUE\pending\$name"
          Remove-Item $activeJob -Force -ErrorAction Ignore
          Log "requeued $name (resume form; preempted $n times, not before +$wait min)"
          Ntfy 'training paused' "FORTNITE-OP: $game started - $($j.desc) requeued, resumes after $wait game-free min"
        }
        $activeJob = $null
      } else {
        Ntfy 'training paused' "FORTNITE-OP: $game started - training killed"
      }
    } else {
      Log "game running ($game), nothing to yield"
    }
  } else {
    $gameFree = ([DateTime]::Now - $lastGameSeen).TotalMinutes -ge $RESUME_AFTER_MIN
    if ($activeJob -and $trainers.Count -eq 0) {
      # job's processes ended on their own. A job that names an exit_file is archived by it:
      # done\ only when it holds 0; any other code, or none (a crash or kill before the job
      # wrote it), goes to failed\ with an alert. A job without one is archived to done\ (its
      # own success marker is the record).
      $name = Split-Path $activeJob -Leaf
      $to = Get-JobOutcome $activeJob
      if ($to -eq 'done') {
        Move-Item $activeJob "$QUEUE\done\$name" -Force -ErrorAction Ignore
        Log "job finished -> done\$name"
      } elseif ($to -like 'resume *') {
        # paused by its wrapper (window end, or dispatched outside the window): back to pending
        # with the wrapper's not_before. Not a game preemption, so the preemption count resets.
        $j = Get-Content $activeJob -Raw | ConvertFrom-Json
        $nb = [DateTime]::MinValue
        $nbRaw = ($to -split '\s+')[2]
        if (-not ($nbRaw -and [DateTime]::TryParse("$nbRaw", [ref]$nb))) { $nb = [DateTime]::Now.AddMinutes(30) }
        $j | Add-Member -NotePropertyName requeues -NotePropertyValue 0 -Force
        $j | Add-Member -NotePropertyName not_before -NotePropertyValue $nb.ToString('o') -Force
        $pname = $name -replace '\.fortnite-op', ''
        $j | ConvertTo-Json | Set-Content "$QUEUE\pending\$pname"
        Remove-Item $activeJob -Force -ErrorAction Ignore
        Log "job paused by its wrapper -> pending\$pname, not before $($nb.ToString('ddd HH:mm'))"
      } else {
        New-Item -ItemType Directory -Force -Path "$QUEUE\failed" -ErrorAction Ignore | Out-Null
        Move-Item $activeJob "$QUEUE\failed\$name" -Force -ErrorAction Ignore
        Log "job ended ($to) -> failed\$name"
        Ntfy 'queue job FAILED' "FORTNITE-OP: $name ended ($to) - moved to failed\"
      }
      $activeJob = $null
    }
    if ($gameFree -and -not $activeJob -and $trainers.Count -eq 0) {
      # FIFO by NAME (001_, 002_, ...) — mtime ordering ran 002 before a
      # regenerated 001 on 2026-07-18
      # ... skipping a job still in its requeue cooldown (an unreadable not_before is not a
      # cooldown: the job is dispatched and a bad spec fails loudly below)
      $next = Get-ChildItem "$QUEUE\pending\*.json" -ErrorAction Ignore | Sort-Object Name | Where-Object {
        $cdRaw = $null
        try { $cdRaw = (Get-Content $_.FullName -Raw | ConvertFrom-Json).not_before } catch {}
        $cdUntil = [DateTime]::MinValue
        -not ($cdRaw -and [DateTime]::TryParse("$cdRaw", [ref]$cdUntil) -and $cdUntil -gt [DateTime]::Now)
      } | Select-Object -First 1
      if ($next) {
        $claim = "$QUEUE\running\$($next.BaseName).fortnite-op.json"
        try { Move-Item $next.FullName $claim -ErrorAction Stop } catch { $claim = $null }
        if ($claim) {
          # fail LOUDLY: an unparseable job or a failed process-create goes to
          # failed\ with an alert — the 000_test job was silently archived as
          # "finished" when its JSON didn't parse.
          $j = $null
          try { $j = Get-Content $claim -Raw | ConvertFrom-Json } catch {}
          $r = $null
          # a B-segment job is archived by its exit code, so it must name the file, and a
          # stale one from an earlier run is removed before the launch
          $noExitFile = ($j -and "$($j.cmd)" -match $EXIT_FILE_JOBS -and -not $j.exit_file) -or
            ($j -and $j.exit_file -and -not (Test-ExitFilePath "$($j.exit_file)"))
          if ($j -and $j.exit_file -and -not $noExitFile) { Remove-Item $j.exit_file -Force -ErrorAction Ignore }
          if ($j -and $j.cmd -and -not $noExitFile -and -not ($j.exit_file -and (Test-Path $j.exit_file))) {
            $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
              -Arguments @{ CommandLine = $j.cmd }
          }
          if (-not $j -or -not $j.cmd -or $r.ReturnValue -ne 0) {
            New-Item -ItemType Directory -Force -Path "$QUEUE\failed" -ErrorAction Ignore | Out-Null
            Move-Item $claim "$QUEUE\failed\" -Force -ErrorAction Ignore
            Log "BAD JOB $($next.BaseName): parse=$([bool]$j) exit_file_ok=$(-not $noExitFile) rc=$($r.ReturnValue) -> failed\"
            Ntfy 'queue job FAILED' "FORTNITE-OP: $($next.BaseName) bad job spec or launch failure - moved to failed\"
          } else {
            $activeJob = $claim
            Log "DISPATCHED $($next.BaseName): $($j.desc) (pid $($r.ProcessId))"
            Ntfy 'job dispatched' "FORTNITE-OP picked up: $($j.desc)"
          }
        }
      } else {
        Log 'idle, queue empty'
      }
    } elseif (-not $gameFree) {
      Log 'game-free cooldown'
    } else {
      Log "job running ($($trainers.Count) procs)"
    }
  }
  Start-Sleep $POLL_S
}
