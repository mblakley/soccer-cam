# Deploy helper (read-only): snapshot every legacy B chain input with size, mtime and sha256, and
# the gate repo's checked-out head, into gate\bundles\legacy_B_inputs_<time>.json. 008f checks
# existing records against these snapshots. Run by hand at deploy, not through the queue.
$g='G:\pipeline_work\test\gate'; $ts=(Get-Date).ToString('yyyyMMdd_HHmmss')
$files = @("$g\models\B.onnx", "$g\models\B_export\rfdetr-small.onnx", 'G:\ballresearch\selector\selector_v7.npz')
$files += (Get-ChildItem "$g\clips" -File | sort Name | % FullName)
$files += (Get-ChildItem "$g\chain\B" -Recurse -File | ? { $_.Extension -ne '.mp4' } | sort FullName | % FullName)
$files += 'F:\Heat_2012s\2026.05.31 - vs Spencerport gold 2 (away)\game.json','F:\Heat_2012s\2026.07.12 - vs Niagara Falls Soccer Club (away)\game.json','F:\Heat_2012s\2026.07.06 - vs Chili Vortex (away)\game.json'
$rows = foreach ($f in $files) { $i = Get-Item -LiteralPath $f; [ordered]@{ path=$f; size=$i.Length; mtime=$i.LastWriteTimeUtc.ToString('o'); sha256=(Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash.ToLower() } }
$git = 'C:\Program Files\Git\cmd\git.exe'
$head = (& $git -C "$g\repo" symbolic-ref -q HEAD); $sha = (& $git -C "$g\repo" rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $sha -notmatch '^[0-9a-f]{40}$') { throw "git rev-parse HEAD failed: $sha" }
$out = [ordered]@{ taken=(Get-Date).ToString('o'); purpose='legacy B chain inputs, pre-bind snapshot (read-only)'; repo_head_ref=$head; repo_head=$sha; files=$rows }
$p="$g\bundles\legacy_B_inputs_$ts.json"; $out | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $p -Encoding UTF8
"WROTE $p"; (Get-FileHash $p).Hash
$rows | % { "{0} {1} {2}" -f $_.sha256.Substring(0,16), $_.size, (Split-Path $_.path -Leaf) }
"repo $head $sha"
Get-Content "$g\logs\chain_B_heat__2026.05.31_vs_Spencerport_gold_2_away__h2.log" -Tail 1
