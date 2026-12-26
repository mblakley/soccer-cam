# Copy-Clip: a recording copied to this machine, for the job scripts here, which load this file and have Say and Stop-Run.
# The copy must have the SHA-256 of the original. Its size says nothing: Windows gives a file its full size before it is filled, so a copy
# that was stopped half way looks whole (2026-12-26: 617 looks lost to one). The copy gets its name only after the check. A file of an
# earlier run is checked too, and made anew if it differs.
function Copy-Clip([IO.FileInfo]$from, [string]$to) {
  $want = (Get-FileHash -LiteralPath $from.FullName -Algorithm SHA256).Hash
  if (Test-Path -LiteralPath $to) {
    if ((Get-FileHash -LiteralPath $to -Algorithm SHA256).Hash -eq $want) { return }
    Say "the copy of $($from.Name) from an earlier run differs from the original and is made anew"
  }
  Copy-Item -LiteralPath $from.FullName "$to.part" -Force
  if ((Get-FileHash -LiteralPath "$to.part" -Algorithm SHA256).Hash -ne $want) { Stop-Run "refused: the copy of $($from.Name) differs from the original" }
  Move-Item -LiteralPath "$to.part" $to -Force
}
