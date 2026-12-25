# Run-Together: several Python steps side by side, for the job scripts here, which load this file and have
# $Python and Say. Each step writes to its own two files in $logs, which are shown when all have ended. One
# failure fails the job. The steps must not write the same files.
function Run-Together([object[]]$calls, [string]$logs) {
  if (-not $calls) { return }
  New-Item -ItemType Directory -Force $logs | Out-Null
  foreach ($call in $calls) { Say "side by side: $($call -join ' ')" }
  $n = 0
  $steps = @(foreach ($call in $calls) {
    $n++
    $quoted = @('-u') + $call | ForEach-Object { '"' + $_ + '"' }
    $p = Start-Process $Python $quoted -NoNewWindow -PassThru -RedirectStandardOutput "$logs\step$n.out.txt" `
      -RedirectStandardError "$logs\step$n.err.txt"
    $null = $p.Handle   # without this the exit code is lost
    $p
  })
  $steps | ForEach-Object { $_.WaitForExit() }
  for ($i = 1; $i -le $n; $i++) { Get-Content "$logs\step$i.out.txt", "$logs\step$i.err.txt" }
  $bad = @($steps | Where-Object { $_.ExitCode -ne 0 })
  if ($bad) { Say "FAILED: $($bad.Count) of $n steps side by side, exit code $($bad[0].ExitCode)"; exit 1 }
}
