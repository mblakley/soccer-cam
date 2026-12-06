# Equivalence check (2026-12-06, Orchestrator GO, Plan A step 1): does main's ball_detect
# (c2d36abc) give byte-identical candidates to the chain code that made B's gate chains, on the
# same GPU? Runs main's run_pipeline_chain --stop-after ball_detect over the first 2,400 frames
# of Spencerport h1's chain clip (stream-copied, not re-encoded) and compares every sampled frame
# below 2,000 with the chain's detections.json. Exit 0 = byte-equal; 4 = differs (reported).
. G:\pipeline_work\test\gpuq\items\_env.ps1
$sha = 'c2d36abc'
$eq = 'G:\pipeline_work\test\eqcheck'
$er = "$eq\repo"
$chain = "$gate\chain\B\heat__2026.05.31_vs_Spencerport_gold_2_away__h1"
Need-File "$chain\detections.json"
Need-File "$chain\field_polygon.json"
Need-File "$gate\models\B.onnx"
New-Item -ItemType Directory -Force $eq | Out-Null
if (-not (Test-Path "$er\.git")) {
  & $git -C $repo fetch origin gate/verdict-binding-on-main
  & $git -C $repo worktree add --detach $er $sha
}
$head = (& $git -C $er rev-parse --short HEAD)
Precondition ($head -eq $sha) "eqcheck checkout is $sha (got $head)"
$clip = Get-ChildItem $chain -Filter '*.mp4' | ? { $_.Name -ne 'broadcast.mp4' } | Select -First 1
$prefix = "$eq\spc_h1_prefix.mp4"
& $py -c @"
import av, sys
src, dst, n = sys.argv[1], sys.argv[2], 2400
with av.open(src) as i, av.open(dst, 'w') as o:
    s = i.streams.video[0]
    t = o.add_stream_from_template(s)
    k = 0
    for p in i.demux(s):
        if p.dts is None:
            continue
        p.stream = t
        o.mux(p)
        k += 1
        if k >= n:
            break
print('prefix packets', k)
"@ $clip.FullName $prefix
Must 'prefix clip'
$work = "$eq\work_main"
if (Test-Path $work) { Rename-Item $work "work_main_old_$(Get-Date -f MMdd_HHmm)" }
Push-Location $er
& $py -c "import video_grouper, training; print(video_grouper.__file__)"
& $py -u -m training.cli.run_pipeline_chain --input $prefix --polygon "$chain\field_polygon.json" --detector-onnx "$gate\models\B.onnx" --work-dir $work --stop-after ball_detect
$rc = $LASTEXITCODE
Pop-Location
if ($rc -ne 0) { Stamp "ABORT: main's ball_detect failed (exit $rc)"; exit 1 }
& $py -c @"
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
for k in ('schema', 'stride', 'src_w', 'src_h', 'fps'):
    print(k, a.get(k), b.get(k), 'SAME' if a.get(k) == b.get(k) else 'DIFF')
ks = sorted((int(k) for k in b['frames'] if int(k) < 2000))
ka = sorted((int(k) for k in a['frames'] if int(k) < 2000))
same = sum(1 for k in ks if json.dumps(a['frames'].get(str(k))) == json.dumps(b['frames'][str(k)]))
print('sampled frames < 2000: chain', len(ka), 'main', len(ks), 'byte-equal', same)
diff = [k for k in ks if json.dumps(a['frames'].get(str(k))) != json.dumps(b['frames'][str(k)])]
print('first differing frames', diff[:10])
for k in diff[:2]:
    print(k, 'chain', json.dumps(a['frames'].get(str(k)))[:300])
    print(k, 'main ', json.dumps(b['frames'][str(k)])[:300])
sys.exit(0 if ka == ks and same == len(ks) and ks else 4)
"@ "$chain\detections.json" "$work\detections.json"
$rc = $LASTEXITCODE
Stamp "EQCHECK exit $rc (0 = byte-equal)"
exit $rc
