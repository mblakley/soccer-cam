# game_detect.ps1 - game detection for a GPU worker that yields to games (a gaming PC).
# Dot-sourced by queue_runner.ps1 when the box's worker.json turns the guard on. The functions are
# shared with the standalone game guard. The presence beacon and alert topic come from config:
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
# gameplay. Match these by ProcessName prefix before applying the game and path rules.
$GAME_EXCLUDE = @(
  'EpicWebHelper', 'EpicGamesLauncher', 'EpicOnlineServices',
  'SocialClubHelper', 'steamwebhelper', 'Steam', 'RiotClientServices',
  # Launcher and crosshair overlays may hold idle GPU contexts.
  'EOSOverlayRenderer', 'CrosshairX'
)
function Ntfy($title, $body) {
  # Read the secret topic only from the box-local file selected in worker.json.
  if (-not $GD_NTFY_FILE) { return }
  $topic = (Get-Content -LiteralPath $GD_NTFY_FILE -ErrorAction SilentlyContinue | Select-Object -First 1)
  if (-not $topic) { return }
  try {
    Invoke-RestMethod -Uri "https://ntfy.sh/$($topic.Trim())" -Method Post `
      -Body $body -Headers @{Title = $title; Tags = 'robot' } -TimeoutSec 20 | Out-Null
  } catch {}
}
$IDLE_GATE_MIN = 3  # console input idle beyond this = nobody is playing, period

function Get-ConsoleIdleMinutes {
  # A beacon in the interactive session writes GetLastInputInfo as timestamp|idle_seconds.
  # Treat a stale or missing beacon as present for the console-idle check. A game holding
  # the GPU yields unconditionally, independent of the beacon.
  try {
    $line = Get-Content $GD_BEACON -ErrorAction Stop | Select-Object -First 1
    $parts = $line -split '\|'
    $age = ([DateTime]::Now - [DateTime]::ParseExact($parts[0], 'yyyy-MM-dd HH:mm:ss', $null)).TotalSeconds
    if ($age -gt 120) { return 0 }
    return [int]([int]$parts[1] / 60)
  } catch { return 0 }
}
function Watch-Beacon {
  # Restart a beacon with a missing or stale heartbeat even when no game is running.
  try {
    $line = Get-Content $GD_BEACON -ErrorAction Stop | Select-Object -First 1
    $age = ([DateTime]::Now - [DateTime]::ParseExact(($line -split '\|')[0], 'yyyy-MM-dd HH:mm:ss', $null)).TotalSeconds
    if ($age -gt 90) { Start-ScheduledTask -TaskName $GD_BEACON_TASK -ErrorAction Ignore; Log "beacon stale ${age}s - restarted" }
  } catch { Start-ScheduledTask -TaskName $GD_BEACON_TASK -ErrorAction Ignore }
}

$script:cpuSeen = @{}
$script:actStreak = @{}
function Test-Active($p) {
  # CPU deltas distinguish active play from an idle client when training uses the GPU.
  # A new process or two active polls counts immediately; a one-poll blip is only recorded.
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
  # Explicit tray launches can hold an idle GPU context. Exempt them after a quiet poll;
  # the first sighting and a launched game still count.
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
  if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect GPU processes; game guard cannot authorize work' }
  foreach ($ln in $out) {
    if ($ln -match '\s(\d+)\s+(C\+G|C|G)\s') { $pids += [int]$matches[1] }
  }
  return $pids
}
function Get-GameOnGpu {
  # Any game holding the GPU takes precedence over the console-idle and CPU signals.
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
