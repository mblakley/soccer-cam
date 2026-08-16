# Binding the main stream in the kernel — result: works, raises fps, not shippable

Date: 2026-08-16. Camera 192.168.86.24, build 4910 (capture 25 fps).
Companion to `FPS_DEMO_RESULTS.md`, which establishes that the main stream is
pump-limited at ~330 Mpix/s and therefore ~20 fps at 7680×2160.

**Verdict: the bind is issuable at runtime and does raise delivered fps
(20.14 → 22.80 distinct), it does NOT break OSD, snapshots or the stitch — but
it restarts the camera within ~4 minutes, reproducibly, even fully idle. It is
not shippable in this form. Zero flashes were needed or used for any of this.**

Separately and more importantly: **25 fps at 7680×2160 is unreachable no matter
what happens to the pump**, because a stage upstream of it passes only ~22.5
frame-pairs/s (§6).

## 1. What a bind is at the ISF level

`/dev/isf_flow0`, handled by `isf_flow_drv_ioctl` (kflow_common.ko). Bind uses a
different command and a different argument size from set-param:

| cmd | `_IOWR` | arg | driver call |
|---|---|---|---|
| `0xc00c4901` | `('I',1,12)` | 12 bytes | `isf_unit_set_bind` |
| `0xc00c4902` | `('I',2,12)` | 12 bytes | `isf_unit_get_bind` |

The 12-byte argument, read straight off the dispatch — `copy_from_user(sp+0x40,
arg, 12)` then `ldp w1, w2, [sp, #68]` before `bl isf_unit_set_bind`:

```c
struct { u32 ret_slot; u32 src_path_id; u32 dst_path_id; };
```

`isf_unit_set_bind(minor, src, dst)` splits each path_id as
`unit = id>>16, port = id & 0xffff` and enforces direction before touching
anything:

| operand | required port class | branch |
|---|---|---|
| `src` | **out**, `port < 0x80` | `tst w3,#0xff80` → `b.eq` accept |
| `src` | in (`0x80..0xff`) | rejected |
| `dst` | **in**, `port-0x80 <= 0x7f` | accepted |
| `dst` | out (`< 0x80`) | rejected |

So a bind is strictly `some_unit.out[n] -> other_unit.in[m]`, and the operands
for this job are `0x00930000` (VideoProc 2 out[0], the stitcher) and
`0x01110080` (VideoEnc 0 in[0], the main encoder input).

The client is `runtime/isfbind.c` — freestanding aarch64, no libc, 4.3 KB, built
with `aarch64-linux-gnu-gcc -O2 -nostdlib -static -ffreestanding` and pushed to
`/mnt/tmp` with `wget`. `/mnt/tmp` is tmpfs, so a restart removes it and any
bind it made; the experiment is inherently reversible.

## 2. The protocol decode is confirmed, not assumed

`get_bind` on all four encoder inputs, before touching anything:

| path | `get_bind` result | `/proc/hdal/venc/info` says |
|---|---|---|
| `0x01110080` in[0] main | `0x00000000` | `bind_src (null)` |
| `0x01110081` in[1] sub | **`0x00940000`** | `bind_src VIDEOPROC_3_OUT_0` |
| `0x01110083` in[3] ext | **`0x00940001`** | `bind_src VIDEOPROC_3_OUT_1` |
| `0x01110087` in[7] jpeg | `0x00000000` | `bind_src (null)` |

The two bound ports read back exactly the unit/port that `/proc` names
independently, which confirms both the 12-byte layout and the `0x91+N`
VideoProc unit-id mapping. in[0] and in[7] are genuinely unbound — `device`
pumps those two in userspace.

## 3. Issuing it live

```
/mnt/tmp/isfbind set 0x00930000 0x01110080
cmd=0xc00c4901 arg1=0x00930000 arg2=0x01110080 ret_slot=0x00000000 rc=0
```

Accepted, and it takes effect immediately:

```
VIDEOENC 0  PATH & BIND
in  out  state  bind_src
0   0    START  VIDEOPROC_2_OUT_0      <- was (null)
1   1    START  VIDEOPROC_3_OUT_0
3   3    START  VIDEOPROC_3_OUT_1
```

No stop/start of the path was needed; the units were in `START` throughout.

## 4. Measured delivered fps

Frame count over PTS span, `verify/measure_clip_fps.py`, 25 s of live RTSP each
(RTSP and recording measure the same — see `FPS_DEMO_RESULTS.md` §3):

| state | clip | frames / span | **measured fps** |
|---|---|---|---|
| before, pumped | `rtsp25_main.mp4` | 504 / 24.981 s | **20.136** |
| **bound** | `rtsp_bound_main.mp4` | 607 / 25.000 s | **24.240** raw |
| after restart, pumped again | `rtsp_unbound_after.mp4` | 500 / 24.975 s | **19.980** |

The raw 24.240 is **not** all real. PTS delta analysis of the bound clip:

| delta class | count | meaning |
|---|---|---|
| 30–50 ms (on the 40 ms capture grid) | 504 | genuine frames |
| < 20 ms (mostly ~1 ms) | **36** | duplicate pushes |
| > 60 ms | 56 | gaps |

Two producers are feeding the same encoder input: the kernel bind *and*
`device`'s pump, which never stopped (`VIDEOPROC 2 USER PULL` still read
`20, drop 2` after the bind). Discounting the 36 duplicates:

**distinct delivered = 571 frames / 25.000 s = 22.80 fps**, up from 20.14.

That number is exactly the stitcher's output rate (`VIDEOPROC 2 OUT` = 22–23/s),
which is what should happen: the bind removes the pump from the binding
position, and the next stage upstream takes over as the limit.

## 5. What did NOT break

The concern was that OSD is applied in the userspace pump and a direct bind
would lose it. **It does not.**

| thing | before | after bind |
|---|---|---|
| OSD timestamp | `16/08/2026 13:31:37 SUN` top-centre | `16/08/2026 14:41:16 SUN`, present |
| "Reolink" watermark | present | present |
| camera name "soccer-cam" | present bottom-right | present |
| dual-lens stitch | correct, seam clean | correct, seam clean |
| snapshot (`cmd=Snap`) | 876 983 B in 0.4 s | 868 424 B in 0.5 s |

Frames: `F:\archive\duo3_stitch\fps_demo\before_full.png` /
`after_bind_full.png`. OSD is composited by the **encoder**, not the pump —
`/proc/hdal/venc/top` `do_osd` is an encoder stage, and `device` feeds the stamp
separately via `hd_videoenc_set(IN_STAMP_IMG)` on path `0x2200xxxx`, which the
bind does not touch. Path 7 (snapshot) is a different encoder input and is
unaffected.

## 6. What did break: the camera restarts

Reproducible, and it is the bind. Controlled test — bind held, **no recording,
no RTSP, no other activity**, polling only `/proc/uptime`:

```
bind issued at uptime 105 s
t+30 .. t+210 s   uptime climbing normally
t+240 s           *** uptime reset to 17 s -- camera restarted ***
```

Two independent occurrences: once under load (RTSP + a recording, ~10 min) and
once fully idle (~4 min). The first run's restart is also visible in the
netstate log as a fresh `boot_epoch` at 22:50:48.

Cause is the double-feed in §4. `device`'s pump keeps pulling frames from
`VIDEOPROC 2` out[0] and pushing them into an encoder input the kernel is now
also filling, so buffer reference/release accounting on that port is being
driven by two owners. The 36 duplicate pushes per 25 s are the visible symptom;
the restart is the same defect once the accounting diverges far enough.

Recovery is free: `/mnt/tmp` is tmpfs and the bind is runtime-only, so the
restart itself reverts everything. Confirmed — `isfbind` absent, in[0]
`bind_src (null)`, delivered fps back to 19.98, netstate daemon in control.

## 7. Why the permanent form is not a small patch

To ship this, `device` must stop pumping path 0 and issue the bind itself. That
requires finding the pump loop in `device`, and `device` does not expose the
ioctl numbers to static search:

| searched for | in `device` | in `libbase.so` |
|---|---|---|
| `movz w?, #0x490b/0x490c/0x4901/0x4905/0x490a` | **0 sites** | n/a |
| `movk w?, #0xc020/#0xc00c, lsl #16` | **0 sites** | n/a |
| 32-bit literals `0xc020490b` etc. | **0** | 0 |
| string `isf_flow0` | 1 | — |

`device` opens `/dev/isf_flow0` and the earlier `LD_PRELOAD` traces prove it
issues `0xc0204905` at runtime, so the command numbers are computed — an
`_IOWR` built from a variable `nr`, not folded to a constant. HDAL is statically
linked into `device` (no `hd_*` dynamic symbols; it links only libbase,
libstreambuffer, mbedtls, libstdc++, libc). Locating the pump therefore means
recovering the ioctl dispatch by dataflow through a 4.9 MB stripped C++ binary,
which is the `APP_REPLACEMENT_DESIGN.md` project, not a patch.

## 8. The ceiling that makes this moot at 7680×2160

Even a perfect, stable bind cannot reach 25 fps, because the limit above the
pump is not the stitcher's compute — it is **frame pairing between the two
sensors**:

| stage | rate at capture 25 fps |
|---|---|
| `VIDEOCAP 0` out | 25/s, drop 0 |
| `VIDEOCAP 2` out | 25/s, drop 0 |
| → expected into stitcher | 50/s |
| **`VIDEOPROC 2` IN PUSH** | **44–45/s** (measured twice) |
| `VIDEOPROC 2` OUT | 22–23/s |

~10 % of frames never pair. `dmesg` floods with
`isp_dev_get_sync_item: sync info not match (0, 0, 39, 14, 14, 0)` and
`(2, 2, 32, 7, 7, 0)` — the two sensors' frame counters are offset, so the ISP
discards the unmatched ones. That caps the stitched stream at ~22.5 pairs/s,
which is precisely the 22.80 fps the bind delivered.

**So the ordering of limits at 7680×2160 is: pump 19.9 → sensor pairing 22.5 →
sensor 25.0 → encoder 28.0.** Removing the pump moves the wall from 19.9 to
22.5, and no further. Reaching 25 needs the pairing fixed as well, and that is a
separate investigation (both sensors are `nvt_sen_os08c10_slave` driven by the
SoC TGE, so they should be lock-stepped and are not).

## 9. Recommendation

1. **Do not ship the runtime bind.** It restarts the camera in minutes.
2. **The cheap win available today is geometry, not binding.** `4096×1152`
   already delivers **22.17 fps** with stock firmware and no patch
   (`FPS_DEMO_RESULTS.md` #6) — within 0.6 fps of what a fully working bind
   would give at 7680×2160. If frame rate matters more than resolution, that is
   free and safe right now.
3. **If full-resolution frame rate is worth real effort**, the order is: fix the
   dual-sensor pairing first (it caps everything at 22.5 and may be a
   configuration problem), and only then remove the pump — otherwise the pump
   work buys 2.7 fps and inherits a 22.5 ceiling anyway.
4. The `device` pump removal belongs with `APP_REPLACEMENT_DESIGN.md`, not as a
   binary patch.

## 10. Reproducing

```bash
# build + push (host)
aarch64-linux-gnu-gcc -O2 -nostdlib -static -ffreestanding \
    -o isfbind runtime/isfbind.c
python -m http.server 8099 &
# on camera
wget -q -O /mnt/tmp/isfbind http://<host>:8099/isfbind && chmod 755 /mnt/tmp/isfbind
/mnt/tmp/isfbind get 0x01110081          # sanity: should print 0x00940000
/mnt/tmp/isfbind set 0x00930000 0x01110080
grep -A6 "VIDEOENC 0  PATH & BIND" /proc/hdal/venc/info
# measure, then let it restart -- or restart deliberately -- to revert
```

Do not leave it bound unattended.
