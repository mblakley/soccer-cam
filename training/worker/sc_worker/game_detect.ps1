# game_detect.ps1 - game detection for a GPU worker that yields to games (a gaming PC).
# Dot-sourced by queue_runner.ps1 when the box's worker.json turns the guard on. The functions are
# the ones the standalone game guard used (fop/game_guard.ps1), unchanged except that the presence
# beacon file, its task and the alert-topic file come from the box config:
#   $GD_BEACON       file the presence beacon writes "yyyy-MM-dd HH:mm:ss|idle_seconds" to
#   $GD_BEACON_TASK  the scheduled task that runs the beacon (restarted when its file goes stale)
#   $GD_NTFY_FILE    file holding the push-alert topic (no file: no alerts)
# The caller defines Log($m). Get-ActiveGame is the one decision the runner calls each poll.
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
function Ntfy($title, $body) {
  # The topic is a secret: it lives only in D:\ph1\ntfy_topic.txt on the box. No file, no alerts.
  $topic = (Get-Content $GD_NTFY_FILE -ErrorAction SilentlyContinue | Select-Object -First 1)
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
    $line = Get-Content $GD_BEACON -ErrorAction Stop | Select-Object -First 1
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
    $line = Get-Content $GD_BEACON -ErrorAction Stop | Select-Object -First 1
    $age = ([DateTime]::Now - [DateTime]::ParseExact(($line -split '\|')[0], 'yyyy-MM-dd HH:mm:ss', $null)).TotalSeconds
    if ($age -gt 90) { Start-ScheduledTask -TaskName $GD_BEACON_TASK -ErrorAction Ignore; Log "beacon stale ${age}s - restarted" }
  } catch { Start-ScheduledTask -TaskName $GD_BEACON_TASK -ErrorAction Ignore }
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

$script:cpuSeen = @{}
$script:actStreak = @{}
$script:trayCpu = @{}
$script:trayIdle = @()

function Get-ActiveGame {
  # The game that must make our job yield, or $null. A game holding the GPU always counts (the
  # physical hazard); a game process busy off the GPU counts unless the console has been idle
  # $IDLE_GATE_MIN minutes (an unattended client); a one-poll blip never counts.
  Watch-Beacon
  Update-TrayIdle
  $det = Detect-Game
  $gpuGame = Get-GameOnGpu
  if ($gpuGame) { return $gpuGame }
  if ($det -and $det.Kind -eq 'blip') { Log "game blip ($($det.Name)) ignored - needs 2 consecutive active polls"; return $null }
  if ($det) {
    $idleMin = Get-ConsoleIdleMinutes
    if ($idleMin -ge $IDLE_GATE_MIN) { Log "game proc active ($($det.Name)) off-GPU, console idle ${idleMin}m - unattended client, ignoring"; return $null }
    return $det.Name
  }
  return $null
}
