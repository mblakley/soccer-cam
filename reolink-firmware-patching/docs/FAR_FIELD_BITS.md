# Far-field detail: where the main stream's bits go

**Status (2026-11-28): the offline analysis below was written on 2026-11-27
with the camera disconnected. The camera sessions of 2026-11-27 and 2026-11-28
then ran most of the plan at the end of this document.** Builds 4922 to 4925
were flashed; 4925 is on the camera. What the camera showed is recorded in
`training/docs/EXPERIMENTS.md`, EXP-ENC-07 to EXP-ENC-12, and each passage here
that a session answered or overturned says so in a line starting **On the
camera**. Where this document and those entries differ, the entries are right.

Everything under "Measured" comes from archived game recordings and is
reproducible with `verify/stream_quality.py`.

Still not measured anywhere: the bands on a real pitch, in a recording made by
the camera's own encoder at a game.

The complaint: the far side of the pitch is blocky. The far ball is 3 to 8
pixels across, so detail lost there is the detail the detector and the viewer
need most.

## Measured

Two full 5-minute main-stream segments from away games, 7680x2160 H.265,
recorded on the 20480 kbps build:

| | Lakefront 2026-06-10 | Niagara Falls 2026-07-12 |
|---|---|---|
| video bitrate | 20.71 Mbps | 20.57 Mbps |
| frame rate delivered | 19.75 fps | 19.62 fps |
| keyframe interval | every 20 frames (1 s) | every 20 frames (1 s) |
| mean keyframe | 894 KB | 1023 KB |
| mean other frame | 90.9 KB | 84.1 KB |
| **keyframes' share of all bits** | **34.1 %** (7.06 Mbps) | **39.0 %** (8.02 Mbps) |
| left for the other 19 frames | 13.65 Mbps | 12.55 Mbps |

Three things follow.

**1. The stream is at its cap during games.** All nineteen full-length
Lakefront segments are 777 to 785 MB. So no setting can add bits; it can only move
them. This confirms the premise of `ENCODER_ROI_QP.md` on game footage; the
14 to 16 Mbps figures in `FIRMWARE_PATCH_NOTES.md` were indoor test scenes.

**2. A third of the bits buy keyframes.** One frame in twenty takes 34 to 39 %
of the stream. A keyframe is ten times the size of the frames between it.

**3. The far field pays for it once a second.** Per-region metrics on the
Lakefront segment, 100 frames from 2:00 in (regions inside the confirmed field
polygon, far touchline at y of about 160 to 330, near at 1060 to 1470):

| region | frames | blk8 | blk16 | blk32 | blk64 | detail |
|---|---|---|---|---|---|---|
| far (2496,180 2816x256) | all | 1.049 | 1.078 | 1.063 | 1.020 | 7.77 |
| | keyframes | 1.059 | 1.090 | 1.118 | 1.085 | 8.70 |
| | last of cycle | 1.049 | 1.076 | 1.047 | 1.012 | 7.36 |
| near (2496,1100 2560x256) | all | 1.025 | 1.033 | 1.054 | 1.053 | 32.08 |
| | keyframes | 1.068 | 1.122 | 1.254 | 1.249 | 34.01 |
| | last of cycle | 1.023 | 1.024 | 1.022 | 1.027 | 32.00 |

`blkN` is the blockiness index on the N-pixel grid (1.0 means no coding
structure). `detail` is mean absolute Laplacian.

- Far-field detail falls **15 %** between a keyframe and the frame before the
  next one (8.70 to 7.36), then snaps back. The near field loses 6 %. This is a
  1 Hz pulse in exactly the region that can least afford it.
- On the 8 and 16 pixel grids the far field carries about twice the near
  field's excess (0.049 and 0.078 against 0.025 and 0.033).
- The far band holds a quarter of the near band's detail, so it is cheap: bits
  moved there go a long way.

## How much bitrate would be enough (estimated 2026-11-27)

**The stream runs at QP 34 to 35.** Read from the slice headers of a 10 s
Lakefront clip (`ffmpeg -bsf:v trace_headers`): keyframes QP 34 to 35, other
frames QP 33 to 35, mean 34.2. The rate controller's allowed range is 25 to 51,
so the stream is nowhere near its floor. The headers also show Main profile,
level 5.0, 64-pixel CTBs, and per-block QP deltas enabled down to 16x16. This is
the frame-level QP; the per-block values after AQ cannot be read with any tool
we have.

**QP 35 is coarse for a far ball.** The quantiser step roughly doubles every 6
QP: about 36 at QP 35, about 18 at QP 29. A ball 3 to 8 pixels wide is a small,
low-contrast blob, and a blob whose transform coefficients fall under the step
is rounded away. **ESTIMATE, not measured:** the far field needs about QP 28 to
29, six steps lower than it gets.

**What that costs, by proxy.** Two seconds of the Lakefront clip, cut into four
full-width bands and re-encoded with x265 at fixed QP 35 and QP 29 (same GOP, no
B-frames, AQ off):

| band (rows) | share of frame | share of bits at QP 35 | cost of QP 35 → 29 |
|---|---|---|---|
| above the far touchline (0–159) | 7 % | 2.5 % | ×1.54 |
| far band (160–479) | 15 % | **4.4 %** | ×1.67 |
| rest of the pitch (480–1471) | 46 % | 45.1 % | ×1.53 |
| foreground below the near touchline (1472–2159) | 32 % | **48.0 %** | ×1.48 |
| whole frame | | | ×1.51 |

- **Uniformly, the answer is 31 to 41 Mbps.** ×1.51 on today's 20.7 Mbps is
  31 Mbps, and that is a floor: the source was already quantised at QP 35, so
  the detail a clean source would add at QP 29 is missing from the estimate.
  The usual rule (bitrate doubles per 6 QP) gives 41 Mbps.
- **For the far band alone, it is under 1 Mbps.** That band takes 4.4 % of the
  bits. Six QP lower costs it ×1.67, about 0.7 Mbps on the proxy, perhaps
  1.5 Mbps on a clean source.
- **Half the stream is spent below the near touchline.** At this field the
  bottom third of the picture is sideline and spectators, and it takes 48 % of
  the bits.

So raising the cap is the expensive way to get there: of every extra bit a
higher uniform bitrate buys, about 4 % lands on the far band. A window on the
far band (lever 2) asks the encoder for the same six QP at a twentieth of the
cost, and a 2 s keyframe interval (lever 1) frees several times what it needs.

Limits of this: one 2 s clip from one game; x265 is not the camera's encoder;
the proxy ignores AQ, which may already favour the flat far band.

## Putting the bits on the field (2026-11-27)

Goal as Mark stated it: most of the stream should go to the field polygon; the
sidelines and sky may look as bad as they like.

**Today the field gets about a third.** Same Lakefront clip, same x265 proxy,
with everything outside the confirmed field polygon blacked out and then the
reverse: the polygon is 35 % of the frame and takes 35 to 37 % of the bits. About
65 % of the stream, some 13 Mbps, is spent outside it.

| region | share of frame | share of bits |
|---|---|---|
| field polygon | 35 % | ~36 % |
| corners: inside the polygon's rows (160–1471) but outside it | 26 % | ~13 % |
| outside those rows (mostly foreground) | 39 % | ~51 % |

**What each mechanism can do with that.** Estimates, assuming the starved area
drops to a third of its present cost:

| mechanism | shape | field's share of bits | status |
|---|---|---|---|
| one ROI window on the field's rows | rectangle | ~36 % → ~60 %, about ×1.7 | proven on hardware (builds 4922 and 4923, EXP-ENC-08/09): the window moves bits |
| ten ROI windows | staircase around the polygon | → ~80 %, about ×2.2 | handler patched (`ROIQP_MULTIWIN=1`, build 4923, `ENCODER_ROI_QP.md` section 4b); **flashed 2026-11-28 and working**: windows are independent, a bad index is refused, and where two overlap the lower index wins (EXP-ENC-09). The daemon drives one window in 4923; ten from `winN=` lines in build 4924 (flashed 2026-11-28, exercised through `roi.conf`). `fieldroi --bands -10,-6,-3` writes three depth-graded bands (EXP-ENC-10); chain run on the camera with a real game frame, not yet on a live game. Build 4925 added `S38_FieldRoi`, which runs that chain by itself when recording starts; on the camera it installed bands on a scene that was not a field (EXP-ENC-12). Build 4926 (flashed 2026-11-28, current on the camera) closes that: the detector must see its outline follow the picture, and the hook keeps looking while the recording runs (EXP-ENC-13). Off by default; not yet run at a real pitch |
| per-block QP map | the polygon itself | slightly better than ten windows | only reachable from inside `device` |
| privacy masks (`SetMask`) | black rectangles | masked area costs almost nothing | no flash; the camera reports the `mask` ability. Count and timing unverified. **The masked picture is gone, not degraded** |

A single rectangle captures most of the gain because most of the waste is one
full-width band of foreground. ×1.7 on the field is about four QP; ×2.2 is about
seven.

**The window has to be set per game.** Across the 23 Reolink games of 2026 with
a field polygon, the far touchline's top row ranges from 110 to 543 and the near
touchline's bottom row from 1283 to 2154. In four games the field runs to the
bottom edge of the frame. No fixed window fits; the horizontal extent barely
varies, so a per-game config is two numbers (top row, bottom row). The camera
finds them itself: `fieldroi` (below) reads them off a snapshot, and
`S38_FieldRoi` runs it when recording starts and keeps checking while the
recording runs (build 4926, EXP-ENC-13). The hook is off by default; with it
off the two numbers reach the camera as a hand-written `roi.conf` on the SD
card.

## Levers, in the order to try them

### 1. Keyframe interval (no flash)

`GetEnc` reports `gop` with range 1 to 2 for the main stream, as a multiple of
the frame rate. The daily-driver setting in `PATCHING_GUIDE.md` is 1x, and the
footage confirms it: a keyframe every 20 frames.

Setting `gop=2` halves the number of keyframes. If keyframe size stays the same,
that frees 3.5 Mbps (Lakefront) to 4.0 Mbps (Niagara Falls) for the frames
between, **26 to 32 % more** than they get now. This is an upper bound: the rate
controller is free to spend some of it on bigger keyframes instead.

Costs, all bounded:

- Power-cut recovery loses up to one keyframe interval: 2 s instead of 1 s.
- Seeking decodes up to 40 frames instead of 20.
- The 1 Hz pulse becomes a 0.5 Hz pulse.

**On the camera (EXP-ENC-07):** `gop` through the API works: `gop=1` gives a
kernel GOP of 20 frames and `gop=2` gives 40. The camera is now left at `gop=2`;
the June and July footage above was recorded at `gop=1`. At 5 Mbps on a TV
scene the keyframe share fell from 23 % to 14 %, and the mean QP of the frames
between did not move by more than the noise of that scene. Whether the freed
bits help the far field on a game is not measured.

`ReolinkCamera.apply_optimal_settings` sends `gop=40`, which is outside the 1 to
2 range. **On the camera:** the camera rejects the whole `SetEnc` (`rspCode -13`)
and changes nothing, so the bitrate sent in the same call is lost too. It should
send `gop=2`. Not fixed in this branch.

Going beyond 2 s would need the range lifted in `router`, the same kind of patch
as the bitrate cap. Not located. Not worth looking for until 2x is measured.

### 1b. The encoder's own rate-control commands (no flash) — found 2026-11-27

The debug node that carries `setroi` also carries rate control. From the help
table in `kflow_videoenc.ko` (file offset 0x380d0 onward, read from the
extracted module):

```
setcbr   PathId Enable StaticTime ByteRate FrameRate GOP InitIQp MinIQp MaxIQp
         InitPQp MinPQp MaxPQp IPWeight            => setcbr 0 1 4 524288 30 15 26 10 40 26 10 40 0
setvbr   ...same, plus ChangePos
setevbr  ...plus KeyPPeriod, KeyPWeight, MotionAQStrength and four more
setfixqp PathId Enable IFixQP PFixQP
setaq    PathId Enable I_Str P_Str MaxAq MinAq
```

If these work, one shell session answers three things with no flash and no
rewrite: whether GOP can go past the API's 2 s, whether the QP floor of 25 can
be lowered, and whether the kernel accepts a byte rate above the 20.5 Mbps the
API refuses (which would place that ceiling in the app, not the encoder).

**On the camera (EXP-ENC-07 to 09): only `setevbr` has been written, and it
works.** What that showed:

- **Rate control is EVBR, not CBR**, so `setevbr` is the command that applies.
  `setcbr`, `setvbr`, `setfixqp` and `setaq` have not been written.
- **`FrameRate` is in thousandths of a frame per second.** 20 fps is `20000`.
  A write with `20` was taken as 0.02 fps, which made the per-frame budget
  effectively unlimited: the stream ran at 29.7 Mbps and QP 28, with nothing
  dropped, for over a minute.
- **The kernel's state is in `/proc/vencrc/info`.** `/proc/hdal/venc/info` shows
  what the app asked for and does not change when the kernel's state does, so
  it is not a readback for these commands.
- `device` did not notice or re-apply its own values.
- A `setevbr` write zeroes the max-frame-size and tolerance fields, which the
  command cannot set. Its GOP argument changed the rate controller's own count
  but not the keyframe cadence, so GOP cannot be taken past 2 s this way.
- **Undoing a `setevbr`:** send `SetEnc` with a different allowed `bitRate`
  (3072 to 10240, or 20480) and then the original one, and check that
  `/proc/vencrc/info` shows `bitrate(gop) 41943040` again. `SetEnc` with
  unchanged values does not re-apply rate control; a restore that relied on it
  left the main stream at 1.2 Mbps for some minutes (EXP-ENC-09).

The proven form, used to hold the stream at 1.2 Mbps for the home tests:
`echo vdoenc setevbr 0 1 0 150000 20000 40 20 35 25 51 35 25 51 0 10 -2 50 30 32 32 32 > /proc/hdal/venc/cmd`.
Lowering the QP floor below 25 has not been tried.

### 2. ROI window on the far band (flash)

`ENCODER_ROI_QP.md`. One rectangle with a QP delta. Because the far band is
low-detail, lowering its QP is cheap.

**On the camera (EXP-ENC-08 to 10):** flashed and working. Build 4922 fixed the
one window, 4923 made ten independent, 4924 drives them from `winN=` lines in
`roi.conf`, 4925 adds the game-start hook and 4926 (current) makes it safe to leave running; `builds/BUILD_LOG.md`
has each. With the stream held at a fixed bitrate, a window with a negative
delta takes bits from outside it and spends them inside. Three depth-graded
bands at −10/−6/−3 were chosen on game footage (EXP-ENC-10).

The rectangle is per-field. The example config assumes the pitch at y 760 to
1660; at Lakefront the far touchline is at y 160 to 330. The pak therefore bakes
a **disabled** default and does nothing until a `roi.conf` is on the card.

### 3. `nr3d` and global AQ strength (no flash)

Open from DECISIONS 2026-06-15: `nr3d` off keeps far more fine texture but adds
noise that costs bits. Worth re-running once levers 1 and 2 have freed some.
`/proc/kdrv_vdocdc/aq` changes global AQ strength live.

### 4. The 20.5 Mbps ceiling itself — traced 2026-11-27, not yet patched

`SetEnc` accepts 20480 kbps and rejects 21504. The camera works in kbps x 1024,
so those are 20,971,520 and 22,020,096 bps. **`device` provisions the main
encode path with a maximum of exactly 20,971,520 (`0x1400000`)**, which is why
20480 is the last value that works: it equals the provisioned maximum.

Checked with objdump against `app_extracted/device` (non-PIE, file offset =
VMA - 0x400000):

```
4983ac  ldr  w2, [x19, #116]       ; which path
4983b0  mov  w3, #0x800000         ; 8,388,608   (the other paths)
4983b8  mov  w0, #0x1400000        ; 20,971,520  (main path)
4983c4  csel w0, w0, w3, eq
4983dc  stp  w0, w3, [sp, #68]     ; into the config struct
49840c  mov  w1, #0x2              ; param 2 = PATH_CONFIG
498414  bl   5cd150                ; hd_videoenc_set
```

A second load of the same constant at `48c098` is stored to `obj+0x2894`, which
the trace found feeding the bitstream-buffer sizing.

**The comparison that rejects** is in the HDAL library linked into `device`,
not in the kernel. A validator at `5c16b0` (called once, from `5c9cd0`, before
the encode path starts) compares each rate-control bitrate with the path's
provisioned bitrate in the per-port shadow config (`port * 0xab8`):

```
5c1a48  ldr  w3, [x5, #28]         ; PATH_CONFIG bitrate (the provisioned max)
5c1a4c  ldr  w4, [x5, #228]        ; the CBR bitrate being asked for
5c1a50  cmp  w4, w3
5c1a54  b.ls 5c1890                ; asked <= provisioned: fine
5c1a68  adrp/add x2 -> "HD_VIDEOENC_PARAM_PATH_CONFIG: path config bitrate(%lu)
                        must be >= HD_H26XENC_CBR: bitrate(%lu)."
5c1a74  mov  w0, #-1
```

`b.ls` is "lower or same", which is why 20480 kbps passes by equality and 21504
fails. The VBR, EVBR and CVBR arms beside it are identical.

**The kernel does not check.** `NMR_VdoEnc_SetCBR` in `kflow_videoenc.ko`
(`.text` 0x10040) stores the byte rate into the per-path object and forwards
it; its only branches are a NULL guard, a log level, a changed-value test and
the path number. The same holds for the VBR / EVBR / CVBR setters, and the
provisioning setter validates resolution and memory range only. (Traced by a
subagent; the CBR setter re-read by me.)

**What the provisioned number sizes.** The kernel sizes the path's output
bitstream ring from it, as byte rate times a buffer length in milliseconds. The
6000 stored next to the bitrate at `4983cc` is very likely that length, giving
20,971,520 / 8 x 6 s = 15.7 MB today (INFERRED: the field name is not
confirmed). The ring comes out of the HDAL media pool, which the device tree
sets at 768 MiB (`hdal-memory/media`, 0x30000000 at 0x10000000). When a frame
does not fit, the kernel drops it and logs `size not enough, drop frame`; it
does not overrun.

**The other loads of `0x1400000` are not bitrates.** The five at `55b2a0`…
`55b4cc` sit in one function that fills a table of Q20 fixed-point constants
(-80.0, -62.0, -40.0, -20.0, 8.0, 30.0, 48.0, and 20.0 scaled by -0.5); it is
some gain curve. `obj+0x2894` is read in exactly two places. As a bitrate the
number lives only at `4983b8` and `48c098`.

So the map is: **one number, provisioned at two instructions in `device`,
enforced by one comparison in `device`, sizing one buffer in the kernel.**

Two ways to go past it:

1. **No flash: the kernel's own rate-control command.** The debug command
   parses cleanly (unlike `setroi` there is no overlap) and reaches the
   unchecked kernel setter. The ring stays sized for 20.5 Mbps, which is about
   4 s of stream at 30 Mbps instead of 6 s.
   **On the camera (EXP-ENC-07):** the mode is EVBR, so the command is
   `setevbr`, not `setcbr`, and the kernel does encode past the ceiling: an
   accidental write ran the main stream at 29.7 Mbps, QP 28, 20 fps, with no
   dropped frames, and `device` did not put its own value back. That write was
   uncontrolled (see lever 1b for why, and for the units and the restore step).
   **A controlled run was done on 2026-11-29 (EXP-ENC-14):** the rate asked is
   the rate delivered at 26.2, 30 and 35 Mbps with every frame present; 40
   loses frames and 50 collapses. The recorder wrote a clean two-minute file
   at 30 Mbps. **Built in on 2026-11-29 (build 4931, EXP-ENC-15):**
   `S39_Bitrate` issues the command while the camera records, 35 Mbps by
   default, and sets it again when the application puts its own rate back
   (seen once in 88 minutes). Recordings are complete to 45 Mbps; over 88
   minutes with rollover 35 lost no more frames than the camera's own rate and
   40 to 45 about three times as many. Still open: a game (the test scene was
   a still room), and whether more bitrate helps the far field. A line written for `setcbr` with `FrameRate`
   given as 20 stood here before the session; it was wrong on both counts and
   has been removed.
2. **Flash: raise the provisioned value.** Change `00 28 a0 52` at file offsets
   `0x983b8` and `0x8c098` in `device` (to `00 40 a0 52` for 32768 kbps), and
   the API cap in `router` (`0x6351c`, the existing patch site) to match. Both
   `device` sites, so the ring is sized for what the path is allowed. **Not
   built.** It touches `device`, the process whose death takes the camera off
   the network.

EXP-ENC-02 says what either is worth: about 4 % of any extra bitrate lands on
the far band.

## Finding the field on the camera (2026-11-27)

The ROI window must follow the field, and the camera records unattended, so the
field has to be found on the camera. `fieldroi/` does that with the project's
existing field-outline model (`training/field_outline`, ResNet18, 10 keypoints),
rewritten as one dependency-free C file and built static for aarch64.

**The model is accurate enough for rows, with padding.** `field_outline_v2` on
five frames from each 2026 Reolink game, against the 14 human-verified polygons
(the model has probably seen most of these games in training, so this flatters
it):

| edge | median error | range | worst single frame |
|---|---|---|---|
| far line (top row) | +19 rows, i.e. too low | -47 to +152 | +179 |
| near line (bottom row) | -93 rows, i.e. too high | -493 to +46 | -642 |

- **Far edge: pad 200 rows upward and all 14 are covered.** Too low is the
  dangerous direction, and padding upward is nearly free (that band is ~4 % of
  the bits).
- **Near edge: weak when the pitch runs to the bottom of the frame.** The four
  worst cases (-184 to -493) are games where the true near edge is row 2154.
  There the model stops short, so the nearest strip of pitch would sit outside
  the window. Near objects are large, so this is the less harmful miss, but it
  is a miss.
- Frame-to-frame scatter is small (far error varies by ~15 rows within a game),
  so the error is a per-scene bias; averaging more frames will not fix it.
- On four July games with no polygon to score against, the overlays look right
  on two inspected by eye (Chili Vortex, Niagara Falls; far line within ~80
  rows).

**The C port matches the model.** `verify/test_fieldroi.sh`: keypoints within
0.25 px of onnxruntime on four games, and the aarch64 build under qemu gives the
same numbers as the host build.

**It refuses blank frames, but only because of a second check.** The network
always answers: shown a uniformly grey or black frame it returns a tidy outline
with ordinary scores. So the tool also checks the picture. Until 2026-11-28 that
check was "the claimed rows are grass-coloured", which refused the blue indoor
dome. It now reads the field's colour from the middle of the claimed field and
requires most of the claimed rows to be that colour, and that colour not to be
grey (EXP-ENC-11). There is no option that turns it off.

**What was open on 2026-11-27, and what the camera sessions found:**

| was open | on the camera |
|---|---|
| Time on the camera | **75 to 82 s at `nice 19`** (EXP-ENC-07, 08, 12), against 2.3 to 4.1 s on a desktop x86. The live stream ran 19.53 fps during a run against 20.0 before and after, with no gap over 87 ms |
| Memory on the camera | MemAvailable went from 120.7 MB to 98.0 MB during a run (EXP-ENC-07) |
| Getting a frame | The tool reads the camera's snapshot format: `cmd=Snap` files are baseline 4:2:0 JPEG, 7680x2160, and it decodes them at one-eighth scale from the DC coefficients alone (under 1 MB instead of 50; mean error under 1.4 grey levels against a full decode). Across 27 games the 1/8-scale input moves the far row by a median of 1 (worst 95) and the near row by 15 (worst 141), nearly always outward. **Wired up:** `S38_FieldRoi` logs in to the local API with the login `S99_NetState` already holds and fetches the snapshot with busybox `wget` (0.4 s). Taking a snapshot **while recording** has still not been measured: the camera does not record at home |
| When to run | Built as `S38_FieldRoi`: 60 s after recording starts, then up to five looks, and the bands go in only when two looks in a row agree within 96 rows. Build 4925's version installed bands on a TV showing a dark web page and never looked again (EXP-ENC-12). Build 4926's detector refuses that scene, and the hook looks again 180 s after installing and every 15 minutes after, replacing bands when the field has moved and retrying when it has none (EXP-ENC-13). **Off by default**; not yet run at a real pitch |
| A window that works at all | Proven (lever 2) |
| A real pitch | **Still open.** The detector has read archived game frames on the camera, never the camera's own snapshot of a real field |

## The plan for the first camera sessions, and how it went

**This was written before the camera was connected and is kept as the record of
what was planned. It was carried out on 2026-11-27 and 2026-11-28.** Do not
follow it as a procedure for the camera as it is now: the camera is on build
4925, not 4921, and several steps said to check things that turned out not to
exist. Each phase ends with what happened; the full results are EXP-ENC-07 to
EXP-ENC-12.

**Decided 2026-11-27 (Mark: "you decide"):**

- **No `device` bitrate patch is built yet.** It is the riskiest change on the
  list (it touches the process that owns the network) for the smallest expected
  gain (about 4 % of extra bitrate reaches the far band). Phase B answers
  whether more bitrate helps at all, with no flash. Build it only if it does.
- **No SD-card auto-run hook in 4922.** The session runs `fieldroi` by hand from
  the root shell. An auto-run hook is for unattended games and goes in a later
  build, once the detector has been timed and proven on the camera.
- **Flash order: 4922, then 4923.** One string change first, code second.

**The scene must be rate-limited, or every result is a false negative.** A
static indoor scene encodes at about 1.2 Mbps against the 20 Mbps cap
(`BUILD_LOG.md`, rollover measurements). There the encoder already sits at its
QP floor with bits to spare; moving bits around changes nothing. Point the
camera at something busy: game footage looping on a screen that fills as much
of the frame as possible, or outdoors at foliage. If the measured bitrate is
still under the cap, lower `bitRate` with `SetEnc` until the cap binds.

Local setup: `camera.env` (git-ignored), the static aarch64 `fieldroi` and its
weights in `builds/out/fieldroi/`, and the paks in the firmware folder. The
camera turned out to be at 192.168.86.22, which is neither the `camsh.py`
default nor the address in `shared_data/config.ini`.

### A. Read-only baseline (nothing on the camera changes)

1. **Find it and identify the build.** `http://<cam>/downloadfile/soccercam/build.txt`
   names the pak the camera runs (4921 at the time; 4925 now). Root shell on
   tcp/2323 answers (`runtime/camsh.py`).
2. **Save the state to restore later:** `GetEnc`, `GetIsp`, and
   `cat /proc/hdal/venc/info`.
3. **Read what the offline work could not:**
   - `venc/info`: out 0 is the 7680x2160 H.265 path; its `PATH CONFIG` row
     shows `bitrate 20971520` and the buffer length (`enc_ms`); the ROI table
     is empty; the live GOP and QP range.
   - `cat /proc/meminfo` and `cat /proc/hdal/comm/info`: free Linux memory and
     free video pool.
   - `GetEnc` after noting what `gop` the API reports (the code sends 40; the
     range is 1 to 2).
4. **Lock exposure** (`runtime/set_exposure.sh manual 110 20`), **capture 30 s**
   (`verify/stream_quality.py capture`), and confirm the bitrate is at the cap.
   This also confirms the live stream is the same encode path as the recorder
   (`venc/info` lists one 7680x2160 path).

**How A went (EXP-ENC-07):** done. `PATH CONFIG` read `bitrate 20971520`,
`enc_ms 6000`, as traced. The home scene was not rate-limited (7.6 to 9.1 Mbps
at QP 31 to 32), so later tests held the stream down with `setevbr`.

### B. No-flash levers

These revert on reboot. They do **not** revert by re-sending the same `SetEnc`:
see the restore step under lever 1b.

5. **Keyframe interval through the API.** `gop=1`, capture 60 s; `gop=2`,
   capture 60 s; `stream_quality.py compare`. Expect the keyframe gap to go 20
   to 40, keyframe share to drop, far-region detail late in the cycle to rise.
6. **`setroi` negative control** (`ENCODER_ROI_QP.md` 7.1): on 4921 the echo
   must read `QP = 0, QPMode = 0`. The harness already shows this under qemu;
   this is the same line from the real kernel. Then disable it again.
7. **Rate control, one change at a time**: GOP beyond 2 s; then minimum QP
   below 25; then a byte rate above 2,621,440. Capture 60 s at each setting
   that takes. Watch `dmesg` for `size not enough, drop frame` and check
   whether `device` puts its own values back. (As planned this said `setcbr`
   and to read `venc/info` back. Both were wrong: the mode is EVBR and the
   kernel's state is in `/proc/vencrc/info`.)
8. **Global AQ strength** (`setaq`, small values only) if time allows.

**How B went (EXP-ENC-07):** step 5 done, `gop` works and the camera is left at
2. Step 6 done, the bug reproduced on the real kernel. Step 7 partly: `setevbr`
works, its GOP argument does not change the keyframe cadence, an uncontrolled
write ran at 29.7 Mbps; the QP floor and a controlled higher rate were not
tried. Step 8 not done.

### C. The field detector, by hand (no flash)

9. **Put it on the card.** Serve `builds/out/fieldroi/` from this machine and
   fetch both files with the camera's own `wget` into `/mnt/sda/soccercam/bin/`;
   check the md5 of each.
10. **Does a snapshot cost frames?** Capture the stream for 30 s while taking
    `cmd=Snap` three times; `verify/measure_clip_fps.py` on the capture.
11. **Run it** on a snapshot under `time`, at `nice 19`, watching `/proc/meminfo`.
    Record seconds and peak memory. Pointed at a screen or a yard it should
    either find the grass or refuse; pointed indoors it must refuse.

**How C went (EXP-ENC-07):** step 9 could not use `wget` from the PC (the
Windows firewall); a one-shot `tcpsvd` receiver on the camera and an md5 check
did it. Step 10 was not run as written. Step 11 done: 82 s, 120.7 to 98.0 MB,
and it refused the room.

### D. Flash 4922 (format-string fix, daemon disabled by default)

12. `verify/test_setroi_patch.sh <4922 pak> fix`, then `flash/flash_pak.py`.
    Confirm `build.txt` names 4922, the stream still encodes, and `roi.log`
    says the encoder was left untouched.
13. **ROI readback** (7.3): `QP = -6, QPMode = 1` in `dmesg`. That line is the
    only readback: **`/proc/hdal/venc/info` never lists these windows**, with
    or without the fix, so an empty ROI table there means nothing. (As planned,
    steps 12, 13 and 17 said to look for rows in that table.)
14. **ROI A/B** through `roi.conf`: off, `qp=-6`, `qp=0`, and **`qp=+10` as a
    positive control**. A positive delta makes the rectangle visibly worse even
    if the encoder is not rate-limited, so it proves the window reaches the
    hardware and settles pixels against CTUs independently of the scene.
    `roi_qp_heatmap.py` for the picture, `stream_quality.py compare` for the
    numbers. Then a strong window on the "field" rows of the test scene.
15. **End to end:** `fieldroi field_outline_v2.frw snapshot.jpg > roi.conf.new`,
    then `mv roi.conf.new /mnt/sda/soccercam/roi.conf` if it exited 0, and
    watch the daemon apply it within 30 s. (Never redirect straight into
    `roi.conf`: a refusal would leave it empty.)

**How D went (EXP-ENC-08):** flashed, and the window moves bits: on real
footage at a fixed 1.2 Mbps, detail rose 3 to 13 % inside a −8 window and fell
8 % outside. The `qp=+10` positive control of step 14 was not run.

### E. Flash 4923 (ten windows) — only if D passed

16. `verify/test_setroi_patch.sh <4923 pak> multiwin`, flash, same confirmations
    as step 12.
17. Two windows on different indexes: each has its own echo in `dmesg`, and
    each shows in the picture. Then what the harness cannot show: overlapping
    windows, and which wins.
18. An out-of-range index is refused and the camera keeps running.

**How E went (EXP-ENC-09):** all three done. Windows are independent, a bad
index is refused silently, and where two overlap the lower index wins. Builds
4924 and 4925 followed (BUILD_LOG).

### After

19. Restore the saved `GetEnc` / exposure state unless a new setting is being
    kept on purpose. Record results in `training/docs/EXPERIMENTS.md` and decide:
    `gop` default, whether the `device` bitrate patch is worth building, and the
    auto-run hook.

A full-game soak (`ENCODER_ROI_QP.md` 7.6) needs a game.

## Would replacing the firmware remove these limits? (assessed 2026-11-27)

Assessed offline by reading the docs and the extracted firmware; spot-checked
against both. Short version: the limits that are policy live in `device` and
`router`, and the limits that are not policy live in binary kernel modules or
the sensor, which any replacement would have to keep.

- **The SoC is NT98539 (Novatek platform NS02302).** `1_fdt.bin` carries
  `novatek,ns02302`, U-Boot prints `CHIP[NS02302]`, the loader names
  `FW98539A.BIN`, and `device` was built from `cbb/lib/NT98539/`. The "NT9856x"
  in `FIRMWARE_PATCH_NOTES.md` and "NT98530" in `ISF_PARAM_MAP.md` are wrong for
  this unit.
- **Open firmware / own kernel: no path.** OpenIPC's Novatek work lists this
  platform as unsupported ("NS02201/02301/02302/02401 and NA51102 have no
  loader, board trees or QEMU machine to work from", OpenIPC/u-boot PR 99), and
  where it does support Novatek it still runs the vendor's binary media modules.
  It would unlock nothing on the list above.
- **Replacing `device` with our own app: possible, large, and bounded.** It
  would give full encoder control and a recorder that survives power cuts. It
  would not give 30 fps at 7680x2160: `FPS_CEILING.md` puts the sensor readout
  wall at about 26.8 fps. `APP_REPLACEMENT_DESIGN.md` understates the work in
  three ways that later docs establish: HDAL is statically linked into `device`
  and keeps shadow state, so it must be reimplemented rather than replayed;
  `device` also owns the IP address (`BRICK_POSTMORTEM.md`), so a dead app is a
  camera off the network, not "a camera that answers HTTP with no stream"; and
  its "very low risk" first stage is what caused the 4917 outage.
- **Before any of that, lever 1b.** If the debug node's rate-control commands
  work, most of what an app replacement would buy for the encoder is available
  today from a shell.

## Not known (as of 2026-11-28)

| question | state |
|---|---|
| What the bands do to a recording of a real game from the camera's own encoder | **open**; needs a pitch with players. The dB figures in EXP-ENC-10 are an x265 proxy on one 2 s clip |
| Whether `fieldroi` places the field correctly on the camera's own snapshot of a real pitch | **open** |
| How the hook should tell a pitch from a still scene of one colour, and notice a camera moved after the bands went in | answered in build 4926: the outline must follow the picture, and the hook keeps looking (EXP-ENC-13). **Open:** whether that holds at a real pitch, and for outdoor scenes that are neither blank nor a pitch |
| Whether more bitrate helps the far field | **open**; needs a game |
| Whether the stream and the recorder keep up above 20.97 Mbps | answered on a still room: recorded as asked to 45 Mbps, 88 minutes with rollover, default set to 35 (EXP-ENC-15); the live view is clean to 35 (EXP-ENC-14). **Open** over a game |
| Does the rate controller give the bits `gop=2` frees to the frames between, or to bigger keyframes | **open on a game**; no difference visible on a TV scene (EXP-ENC-07) |
| Does `gop=2` survive a day/night switch | **open**. It was still 2 after each reflash of these sessions |
| Whether a snapshot costs frames while recording | **open**; the camera does not record at home |
| What the camera does with `gop=40` from `apply_optimal_settings` | answered: rejects the whole `SetEnc` |
| Whether a rate-control debug write survives | answered: `device` does not re-apply; it lasts until a real `SetEnc` change or a reboot |
| How long `fieldroi` takes on the camera | answered: 75 to 82 s |
| `ENCODER_ROI_QP.md` section 8 | mostly answered by EXP-ENC-08 and 09; that document marks which |
