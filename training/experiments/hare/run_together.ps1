# Run-Together: several Python steps side by side, for the job scripts here, which load this file and have
# $Python and Say. Each step writes to its own two files in $logs, which are shown when all have ended. One
# failure fails the job. The steps must not write the same files. With $atOnce only so many run at a time, and the next one
# starts as soon as one has ended.
function Run-Together([object[]]$calls, [string]$logs, [int]$atOnce = 0) {
  if (-not $calls) { return }
  New-Item -ItemType Directory -Force $logs | Out-Null
  foreach ($call in $calls) { Say "side by side: $($call -join ' ')" }
  $n = 0
  $steps = @()
  foreach ($call in $calls) {
    while ($atOnce -and @($steps | Where-Object { -not $_.HasExited }).Count -ge $atOnce) { Start-Sleep -Seconds 2 }
    $n++
    $quoted = @('-u') + $call | ForEach-Object { '"' + $_ + '"' }
    $p = Start-Process $Python $quoted -NoNewWindow -PassThru -RedirectStandardOutput "$logs\step$n.out.txt" `
      -RedirectStandardError "$logs\step$n.err.txt"
    $null = $p.Handle   # without this the exit code is lost
    $steps += $p
  }
  $steps | ForEach-Object { $_.WaitForExit() }
  for ($i = 1; $i -le $n; $i++) {
    Say "step $i took $([math]::Round(($steps[$i - 1].ExitTime - $steps[$i - 1].StartTime).TotalMinutes, 1)) minutes"
    Get-Content "$logs\step$i.out.txt", "$logs\step$i.err.txt"
  }
  $bad = @($steps | Where-Object { $_.ExitCode -ne 0 })
  if ($bad) { Say "FAILED: $($bad.Count) of $n steps side by side, exit code $($bad[0].ExitCode)"; exit 1 }
}
