# Copy-Clip: a recording copied to this machine, for the job scripts here, which load this file and have Say and Stop-Run.
# The copy must have the SHA-256 of the original. Its size says nothing: Windows gives a file its full size before it is filled, so a copy
# that was stopped half way looks whole (2026-12-26: 617 looks lost to one). The copy gets its name only after the check. A file of an
# earlier run is checked too, and made anew if it differs.
#
# $env:HARE_ORIGINALS names a list of the originals' checksums on this machine: SHA-256, size, change time and "folder\file" of a recording,
# one a line. A recording that stands there with its present size and change time is not read again (half an hour a game over the network);
# every other one is read and added. The copy itself is always read. Without the variable, and for files that are no recording, there is no list.
function Get-OriginalSum([IO.FileInfo]$from) {
  $list = if ($from.Extension -eq '.mp4') { $env:HARE_ORIGINALS }
  $now = "$($from.Length)`t$($from.LastWriteTimeUtc.ToString('o'))`t$($from.Directory.Name)\$($from.Name)"
  if ($list -and (Test-Path -LiteralPath $list)) {
    $known = [IO.File]::ReadAllLines($list) | Where-Object { $_ -match '^[0-9a-fA-F]{64}\t' -and $_.Substring(65) -eq $now } | Select-Object -Last 1
    if ($known) { return $known.Substring(0, 64) }
  }
  $sum = (Get-FileHash -LiteralPath $from.FullName -Algorithm SHA256).Hash
  if ($list) { [IO.File]::AppendAllText($list, "$sum`t$now`r`n") }
  $sum
}

function Copy-Clip([IO.FileInfo]$from, [string]$to) {
  $want = Get-OriginalSum $from
  if (Test-Path -LiteralPath $to) {
    if ((Get-FileHash -LiteralPath $to -Algorithm SHA256).Hash -eq $want) { return }
    Say "the copy of $($from.Name) from an earlier run differs from the original and is made anew"
  }
  Copy-Item -LiteralPath $from.FullName "$to.part" -Force
  if ((Get-FileHash -LiteralPath "$to.part" -Algorithm SHA256).Hash -ne $want) { Stop-Run "refused: the copy of $($from.Name) differs from the original" }
  Move-Item -LiteralPath "$to.part" $to -Force
}
