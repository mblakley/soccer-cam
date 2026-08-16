# What actually limits the Duo 3 PoE to 21 fps (Reolink Duo 3 PoE, NT98530)

Written 2026-08-16 against firmware `IPC_NT15NA416MP.4867_2505072124`, HDAL
`00305000:00305001`, kernel `5.10.168`, board `Novatek NS02302`. The camera was
**alive at 192.168.86.24 throughout** and every live figure below was taken
read-only (`/proc`, `/sys`, `dmesg`, one `GetEnc action=1`). Nothing was flashed,
written, restarted or reconfigured; `drop`/`err` counters stayed at 0 for the
whole session (uptime 375 s → 1450 s).

### Confidence tiers

| tier | meaning |
|---|---|
| **S** | static — read out of the shipped binary; file + symbol/offset given |
| **L** | live — read off 192.168.86.24 this session; the exact command is given |
| **I** | inferred — the arithmetic is shown and the assumption is named inline |

---

## 0. Headline — the premise in the brief is wrong, and the answer is better than 21

Three claims that framed this investigation do not survive contact with the
firmware. They are corrected first because everything downstream depends on them.

| claim as given | verdict | what is actually true |
|---|---|---|
| `fps = 46296 / (rows + 8)`, i.e. PCLK **120 MHz**, HTS 2592 | **wrong** | PCLK is **150 MHz** (`speed_param+0x0c`). Line rate is **57 870.4 lines/s**, not 46 296. |
| "21 fps is the sensor timing ceiling" | **wrong** | The sensor mode's *base* is **25.00 fps** and the driver **clamps at 25.00**. 21 fps is a configured number, reached by *lengthening* VTS from 2314 to 2754. The sensor is being deliberately slowed. |
| "Width is irrelevant to frame rate; only row count matters" | **half true** | True for the sensor (HTS is fixed). **False for the encoder**, whose cost is `w x h`. At 7680 wide the encoder spends its entire budget on width. |

**The binding constraint at 7680x2160 is the H.265 encoder at ~466 Mpix/s
(measured), which allows 25.2 fps for the main stream. Immediately behind it —
0.2 fps behind — is the sensor driver's hard 25.00 fps mode clamp.** 21 fps is
neither; it is a policy value in Reolink's encoder capability table that leaves
~15 % headroom. The realistic ceiling at full resolution is **25 fps**, not 60.

60 fps is reachable, but only at **<= ~900 rows** (7680x896 @ 60), and it is the
*encoder*, not the sensor, that sets that row count.

---

## 1. Evidence base

| artefact | what it is |
|---|---|
| `/proc/hdal/venc/top` | **the key measurement** — per-frame hardware encode time for all three live streams (L) |
| `/proc/hdal/{vcap,vprc,venc}/info` | live pipeline geometry, frame-rate control, per-second frame counters, drop counters (L) |
| `/sys/kernel/debug/clk/clk_summary` | live rate + enable-count for all 293 clocks, incl. every media engine (L) |
| `dmesg` | DRAM size/layout, which SIE/VIE/IFE blocks are powered (L) |
| `nvt_sen_os08c10.ko` `.data` | `mode_basic_param`, `speed_param`, `os08c10_mode_1` I2C table — parsed straight out of the ELF (S) |
| `kdrv_videocapture.ko` `.data` | `kdrv_vie_limit`, `kdrv_sie_limit_98538` (S) |
| `kflow_videoprocess.ko` `.rodata` | the `ctl_ipp_int_ime_path_adj` error strings (S) |
| OS08C10 product brief v1.1, Jul 2024 | the part's published rating (external) |
| `themactep/ingenic-sdk` `t41/os08c10.c` | the only public OS08C10 mode table; independent cross-check on HTS/VTS/SCLK units (external) |

> **Note on Ghidra.** `ghidra_sensor_spec.log` from a prior session dumps
> `mode_basic_param`/`speed_param`/`mipi_param` as **all zeros** — Ghidra loaded
> the relocatable `.ko` with an uninitialised `.data` block. Every data value in
> this document was re-read by parsing the ELF section headers directly, not from
> Ghidra. Ghidra was used only for code.
> New runners: `run_fpsbn_sensor.sh` / `ghidra_fpsbn_sensor.py` and
> `run_fpsbn_vie.sh` / `ghidra_fpsbn_vie.py`, kept in
> `C:\Users\markb\Downloads\Reolink_Duo_3_PoE_2505072124\` — outside the repo.

---

## 2. The sensor — one mode, 25.00 fps, and a hard clamp

### 2.1 The mode table, read out of the ELF

`nvt_sen_os08c10.ko`, `.data` @ file offset `0x008c20`. Symbol sizes from
`.symtab`:

| symbol | `.data` offset | size | note |
|---|---|---|---|
| `mode_basic_param` | `+0x0000` | **320** | stride `0xa0` (from `sen_chg_fps` @ `00102c10`) ⇒ **2 slots, only slot 0 populated** |
| `speed_param` | `+0x0c90` | **40** | stride `0x14` (from `sen_get_info` @ `00103ab4`, `*param_3 < 2`) ⇒ **2 slots, only slot 0 populated** |
| `mipi_param` | `+0x0cb8` | 120 | `{0, 1, 2}` then all zero |
| `os08c10_mode_1` | `+0x0dd0` | **10496** | 656 x 16-byte `{u32 addr, u32 len=1, u32 val, u32 pad}` I2C entries |

**There is exactly one populated sensor mode and exactly one register table.**
`mode_basic_param[1]` (`+0xa0`..`+0x13f`) and `speed_param[1]` (`+0x14`..`+0x27`)
are all zero. **There is no faster mode already compiled in.** (S)

`mode_basic_param[0]`, fields confirmed by their use sites in code:

| offset | value | what it is | how confirmed |
|---|---|---|---|
| `+0x18` | **2500** | `fps_base`, x100 ⇒ **25.00 fps** | `sen_chg_fps_os08c10` @ `00102c10` assigns `DAT_00108bf8` (= base+0x18) to `cur_fps` and `chgmode_fps` (S) |
| `+0x24` | 10 | bit depth | (I) |
| `+0x2c/+0x30` | 3840 x **2162** | crop | matches reg `0x3808/0x380a` below |
| `+0x3c/+0x40` | 3840 x 2160 | output | matches `/proc/hdal/vcap/info` (L) |
| `+0x80` | **2592** | **HTS** | used as `HTS*10/(pclk/1e6)` in `sen_get_info_os08c10` line-time calc (S) |
| `+0x88` | **2314** | **VTS_base** | `sen_chg_fps_os08c10` writes `DAT_00108c68` (= base+0x88) to the VTS registers (S) |

`speed_param[0]` = `{0, 0, 24000000, 150000000, 198000000}`, i.e.
`{clk_src, clk_sel, mclk, pclk, data_rate}` — `clk_sel` is confirmed because
`sen_get_info_os08c10` overwrites `param_3[1]` with 1/2/3 derived from
`sen_power`, matching `sen_os08c10_539.cfg`'s
`id_0_mclk = 0 #CTL_SEN_CLK_SEL_SIEMCLK1` / `id_2_mclk = 1 #SIEMCLK2`. (S)

- **MCLK = 24 MHz**, **PCLK = 150 MHz**.
- `data_rate = 198 000 000` — **unit unresolved**; see §3.3. Do not use it.

### 2.2 The I2C register table agrees exactly

Decoded from `os08c10_mode_1` (S):

| reg | value | meaning |
|---|---|---|
| `0x3800`..`0x3807` | 0,0 → 3871, 2191 | reads **3872 x 2192** — the full active array |
| `0x3808/09` | `0x0f00` = **3840** | output width |
| `0x380a/0b` | `0x0872` = **2162** | output height |
| `0x380c/0d` | `0x0a20` = **2592** | **HTS** |
| `0x380e/0f` | `0x090a` = **2314** | **VTS** |
| `0x3814/15` | `0x11`/`0x11` | X inc 1/1 — **no binning, no skipping** |
| `0x3820/21` | `0x80`/`0x04` | no binning bits set |

The array size 3872 x 2192 matches the OS08C10 product brief exactly, which
confirms the part identification.

### 2.3 The timing closes on itself three ways

```
line rate = pclk / HTS   = 150 000 000 / 2592 = 57 870.37 lines/s
fps_base  = line / VTS   = 57 870.37 / 2314   = 25.008  ==  fps_base field 2500/100  ✓
line time = HTS*10/150   = 2592*10/150        = 172     ==  17.28 us  ✓ (the code's own formula)
```

Three independent fields — `fps_base`, `VTS_base`, `HTS` — plus `pclk` agree to
0.03 %. **PCLK is 150 MHz.** (S)

Cross-check against the only public OS08C10 driver (`ingenic-sdk` t41): it uses
`HTS_reg = 2976`, `VTS = 2520`, `SCLK = 2976*2*2520*20 = 300 MHz` for 20 fps. The
HTS register there counts **2 SCLK per tick**. Applying the same convention here:
`2592 x 2 = 5184` ticks at 300 MHz = 17.28 us — **identical line time**. Novatek
simply books it as 2592 ticks of a 150 MHz half-rate clock. The two derivations
agree, from completely independent sources.

### 2.4 The clamp — this is the hard 25 fps wall

`sen_calc_chgmode_vd_os08c10` @ `00101a80` (S, decompiled, verified directly):

```c
VTS = (VTS_base * fps_base) / fps_req;          // (2314 * 2500) / fps_x100
if (0xffff < VTS) { VTS = 0xffff; fps = ...; }  // low-fps clamp -> 0.88 fps floor
if (VTS < VTS_base) {                           // <<<< HIGH-FPS CLAMP
    chgmode_fps = fps_base;                     // silently forced to 2500
    cur_fps     = fps_base;
    VTS         = VTS_base;                     // 2314
}
return VTS;                                     // -> regs 0x3840[23:16], 0x380e[15:8], 0x380f[7:0]
```

| requested | computed VTS | outcome |
|---|---|---|
| 21.00 fps | 2754 | accepted → 57870.37/2754 = **21.01 fps** — this is the live camera |
| 25.00 fps | 2314 | accepted, exactly at the floor |
| 30.00 fps | 1928 < 2314 | **clamped — silently reset to 25.00 fps** |

Two consequences that matter more than the number:

1. **21 fps is produced by making VTS *longer*, not shorter.** The sensor is
   throttled below its own mode base. Confirmed live: `/proc/hdal/vcap/info`
   shows `3840 2160 RAW12 frc 21/1` on both VIDEOCAP 0 and 2 (L).
2. **Cropping rows buys nothing on the shipped firmware.** The clamp compares
   against `VTS_base` (2314), *not* against the active row count. Ask for 720
   rows at 60 fps and you still get VTS 2314 and 25 fps. Raising the frame rate
   requires **editing the mode table** (a new/edited `mode_basic_param` entry
   plus matching `0x380c..0x380f`), which is a rootfs `.ko` change — not an app
   or router patch.

This also retires a claim in `FIRMWARE_PATCH_NOTES.md` §607: *"`sen_chg_fps_os08c10`
… no hardcoded clamp."* The clamp is real; it lives one call down, in
`sen_calc_chgmode_vd_os08c10`.

### 2.5 What the silicon is actually rated for

The user's belief was 4K60 per sensor. Published, from the OmniVision OS08C10
product brief v1.1 (Jul 2024), verbatim under *maximum image transfer rate*:

| mode | published rate |
|---|---|
| full size, **10-bit** | **60 fps** |
| full size, **12-bit** | **48 fps** |
| DAG HDR, 12/14-bit | 30 fps |

Also: **1.449 um** pixel, **1/2.82"** optical format, 3872 x 2192 array,
**4-lane MIPI** (or 4-channel sub-LVDS), 296 mW. (The "2.0 um / 1/1.8"" figures
belong to the siblings OS08A10/OS08A20, not this part.)

So 4K60 is real **but only at 10-bit**. This pipeline captures **RAW12**
(`/proc/hdal/vcap/info`, L), where the part is rated **48 fps**. The shipped
firmware uses 25.00 — **52 % of what the sensor can do.** The sensor is nowhere
near its own limit; the ceiling is elsewhere.

---

## 3. Capture front end — SIE, and the 150 MHz coincidence

### 3.1 Which blocks are actually powered

From `/sys/kernel/debug/clk/clk_summary` (L). `enable_count` is the column that
matters:

| clock | rate | enable | in the path? |
|---|---|---|---|
| `2f0310000.sie1` | 320 MHz | **1** | yes — sensor 0 |
| `2f0312000.sie3` | 320 MHz | **1** | yes — sensor 1 |
| `2f0311000.sie2` / `sie4` / `sie5` | 320 MHz | 0 | no |
| `2f0320000.vie1` | 320 MHz | **0** | **no — VIE is off** |
| `2f0340000.ife` | **450 MHz** | 2 | yes |
| `2f0400000.ipe` | **450 MHz** | 2 | yes |
| `2f0410000.ime` | **450 MHz** | 2 | yes |
| `2f0500000.vpe` | 440 MHz | 1 | only the 1280x352 sub-path |
| `2f0c20000.dce` | **12 MHz** | **0** | **no — dewarp engine is powered down** |
| `venc_clk` (pll15) | **480 MHz** | 1 | yes |
| `cpu_clk` (pll8) | 162.5 MHz | 1 | 2x Cortex-A53 |
| `pll3` | 333.25 MHz | 1 | no Linux child — DDR PLL candidate (I) |

Corroborated by `dmesg`: `SIE_CLK [O]`, `SIE3_CLK [O]`, `SIE2/4/5_CLK [X]`,
`VIE_CLK [X]`, `IFE_CLK [O]` (L).

**VIE and DCE are both out of the picture.** The 400 Mpix/s `kdrv_vie_limit` is
therefore irrelevant to this pipeline, and there is no hardware dewarp running at
all.

### 3.2 The SIE limit table

`kdrv_videocapture.ko`, `.data+0x1e8`, symbol `kdrv_sie_limit_98538`, 2920 bytes
= 5 x `0x248`. Entry 0, first line (S, read from the ELF):

```
+0x00  00 84 d7 17  80 d1 f0 08  04 00 00 00  03 00 00 00
       400,000,000  150,000,000  4            3
```

It is the only SIE limit table in the module (copied at runtime into
`kdrv_sie_com_limit`, `.bss+0x138`, same 2920 bytes).

| field | value | reading | binding? |
|---|---|---|---|
| `+0x00` | **400 000 000** | SIE pixel-rate ceiling | 3840x2160 @ 400 Mpix/s ⇒ **48.2 fps** — **not binding** |
| `+0x04` | **150 000 000** | max SIE input pixel clock | the sensor runs at **exactly 150 MHz** — **at the limit** (I) |

The `+0x04 = 150 MHz` matching `speed_param.pclk = 150 MHz` to the digit is very
unlikely to be coincidence: **the sensor's pixel clock is pinned to the SoC
capture block's maximum.** The consequence is specific and useful — *you cannot
buy frame rate by raising PCLK.* The only sensor-side levers left are **shorten
HTS** (fewer clocks per line) or **shorten VTS** (fewer lines per frame).

Important caveat, stated plainly: I could **not** find the site that compares
either constant against a computed rate. `vie_chk_limitation` @ `00173498` is a
1-byte external thunk (unimplemented in this module) and `tge_chk_limitation` @
`0011e920` is `return 0;` — an unconditional pass. The only in-module references
to `kdrv_vie_limit` are to `+0x70`/`+0x78`, which are **feature bits** (used by
`kdrv_vie_set_data_format` and `kdrv_vie_set_flip` to reject ycc-compress and
flip), not rates. So both constants are **advertised capability, not enforced
ceilings**, as far as `kdrv_videocapture.ko` goes. (S)

### 3.3 MIPI — two lanes, and this is tighter than it looks

| source | finding |
|---|---|
| `/proc/hdal/vcap/info` (L) | `sen_2_serial_pin_map[0:7] = 0 1 -1 -1 -1 -1 -1 -1` — **2 pins mapped** |
| `device`, `nvt_vcap.cpp` (S) | `local_78 = 2; FUN_0059b2e0(path, 5, &local_78);` with the adjacent error string `vendor_videocap_set(cap_path, VENDOR_VIDEOCAP_PARAM_DATA_LANE, &data_lane)` — **literal 2** |
| OS08C10 brief | the part supports **4** |

**Only 2 of the sensor's 4 MIPI lanes are wired/used.** Payload arithmetic (I):

```
3840 x 2162 x 12 bit x 25 fps = 2.491 Gbit/s   ->  1.246 Gbit/s per lane on 2 lanes
```

The one public OS08C10 driver runs the same part on 2 lanes at **1296 Mbps/lane**.
If that is also this board's rate, the link is at **96 % utilisation at 25 fps**,
and the 2-lane MIPI ceiling is:

```
2 x 1296 Mbit/s / (3840 x 2162 x 12 bit) = 26.0 fps
```

That is a third independent number landing on ~25-26 fps. It is tier **I** — the
per-lane rate is inferred from another board, and `speed_param.data_rate`
(198 000 000) does not decode to anything sensible in bps, Mbps or MHz for any
lane count, so I am not using it. But it is a strong consistency signal, and it
explains *why* Reolink chose a 25 fps mode: **on 2 lanes at RAW12, ~26 fps is all
the link carries.** Wiring the other two lanes is a PCB change, not a firmware
change.

---

## 4. ISP / IPP — and where the `ime_path_adj` failure really came from

IFE, IPE and IME all run at **450 MHz** (L). There is no max-rate table for any
of them: `kdrv_videoprocess.ko` has **zero** OBJECT symbols matching
`limit|max|caps`, and `kdrv_h26x.ko` has exactly one (`vdoenc_max_channel`). (S)

At 1 pixel/clock — the same ratio the encoder is measured at in §5 — the ISP
ceiling for the 2 x 3840x2160 = 16.59 Mpix/frame this pipeline pushes is:

```
450e6 / 16 588 800 = 27.1 fps        (I -- 1 px/clk assumed, not measured)
```

That sits *above* the encoder and *above* the sensor clamp, so the ISP is
third in line, not binding. I could not measure it: unlike `venc`, `vprc` exposes
no `top` timing file, and `/proc/hdal/vendor/{isp,vpe,ae}` return `EIO` on a bare
read (they need a selector written first, which the read-only rule forbids). (L)

### The `ctl_ipp_int_ime_path_adj` failure is not a throughput limit

Builds 4913/4914 failed with
`ctl_ipp_int_ime_path_adj() p0 scl_size (3840,2160) != in_size (3840,720)`.
Located in `kflow_videoprocess.ko` `.rodata` (S, extracted directly):

| `.rodata` off | string |
|---|---|
| `0x0a13a0` | `ERR:%s() p%u precrp w/h (%u, %u) != in_size (%u, %u) or (w, 0) or (0, h)` |
| `0x0a1520` | `ERR:%s() p%u scl_size (%u, %u) != in_size (%u, %u)` |
| `0x0a14a0` | `ERR:%s() p%u postcrp w/h (%u, %u) != scl_size (%u, %u)` |
| `0x09eb00` | `WRN:%s() buf overflow in_size (%d,%d), max size (%d,%d)` |
| `0x095bf0` | `ctl_ipp_int_ime_path_adj` (the `__func__`) |

All three are **equality** checks — "the IME scaler is bypassed on this path, so
pre-crop, scale and post-crop sizes must agree exactly." **It is a geometry
consistency check, not a bandwidth or rate check.** Builds 4913/4914 changed the
input height to 720 and left the IME scaler still configured for 2160, so the
path rejected. That is a *patch* bug. It says nothing about whether the hardware
could run 720p60 — and per §5 and §6, it comfortably could.

---

## 5. The H.265 encoder — the measurement that settles it

`/proc/hdal/venc/top` reports per-frame **hardware** encode time per stream. Two
reads ~5 minutes apart, on three concurrently-running streams of three different
sizes (L):

| stream | codec | w x h | pixels | `hw` min (us) | **Mpix/s** |
|---|---|---|---|---|---|
| 0 | H.265 | 7680 x 2160 | 16 588 800 | 35 335 | **469.5** |
| 0 | H.265 | 7680 x 2160 | 16 588 800 | 35 410 | **468.5** |
| 3 | H.264 | 2560 x 720 | 1 843 200 | 3 957 | **465.8** |
| 1 | H.264 | 1536 x 432 | 663 552 | 1 439 | **461.1** |

Three different resolutions, two different codecs, a 25x spread in frame size —
**all within 1.8 % of the same pixel rate.** This is not a fitted number; it is
the same engine measured four ways.

```
encoder throughput = ~466 Mpix/s
466e6 / 480e6 (venc_clk) = 0.97 pixels per clock  ->  the engine is 1 px/clk at 480 MHz
```

`h26x@2,f0a10000` is a **single** node and `venc_clk` a **single** clock — all
three streams share one engine. So the budget is additive. At the live operating
point:

| stream | fps (L) | ms/frame | ms/s |
|---|---|---|---|
| 0 main 7680x2160 | 21 | 35.410 | 743.6 |
| 3 sub 2560x720 | 20 | 3.957 | 79.1 |
| 1 sub 1536x432 | 20 | 1.439 | 28.8 |
| | | **total** | **851.5 / 1000** |

**The encoder is 85.2 % duty-cycled at 21 fps.** That is the real reason the
number is 21: it is the highest round figure that leaves ~15 % margin.

Main-stream ceiling, substreams unchanged (107.9 ms/s reserved):

```
(1000 - 107.9) / 35.410 = 25.2 fps      <-- THE BINDING CONSTRAINT
1000 / 35.410           = 28.2 fps      (main stream alone)
```

No level check, MB-rate check or resolution clamp exists in the encoder driver to
override this — the H.26x validator surface is entirely QP/GOP/flag/`ddr_id`
shaped, with no width, height, fps or bitrate range check (S). The limit is
physical throughput, not policy.

---

## 6. DDR — not determined; a floor, and why it is probably not the answer

| fact | source |
|---|---|
| **1 GiB total**, single channel (`ddr_id: 0 … size: 0x40000000 active: 1`) | `dmesg` `nvtmem_dram_mapping_init` (L) |
| Linux gets 256 MiB; HDAL media pool `0x10000000`+`0x30000000` = **768 MiB** | `dmesg` `nvtmem_load_hdal_base` (L) |
| `/proc/device-tree/nvt_memory_cfg/dram/reg` = `0x0 + 0x40000000` | (L) |
| **No DDR/DRAM clock exists** anywhere in the 293-entry clock tree | `/sys/kernel/debug/clk` (L) |
| `pll3` = **333.25 MHz**, `enable_count` 1, parent `osc_in`, **no children** | (L) — the only unassigned active PLL, hence the DDR PLL candidate (**I**) |
| `0_loader.bin` / `3_uboot.bin` contain **no** printable DDR strings | (S) |

I could not establish the bus width or data rate. Saying so is more useful than
guessing: a 333.25 MHz DDR clock implies 666.5 MT/s, which at 16-bit is 1.33 GB/s
and at 32-bit is 2.67 GB/s — and the lower of those is **flatly impossible** for
the traffic below, so either `pll3` is not the DDR PLL or the bus is wider than
16-bit. The brief's "16-bit LPDDR4 is a strong candidate" is not supported by
anything I could find.

What *can* be stated is a floor. Traffic estimate at the live 21 fps (I; assumes
NRX12/NVX2 compression at ~0.6x, which is what those formats exist for):

| stage | per frame |
|---|---|
| 2x SIE write NRX12 | ~15 MB |
| 2x VPROC0/1 read + write NVX2 | ~30 MB |
| VPROC2 VSP read 2x + write 7680x2160 + 256x2160 | ~31 MB |
| VENC read main + H.265 reference traffic | ~35 MB |
| substream chain | ~7 MB |
| **total** | **~118 MB/frame -> ~2.5 GB/s at 21 fps** |

The pipeline sustains this with **zero drops on every stage** (`vcap` 21/21/21,
`vprc` 21/21/21, `venc` 20/20/20, all `drop`/`err` = 0, L). **So DDR delivers at
least ~2.5 GB/s and is demonstrably not the binding constraint at 21 fps.** At
25 fps the same estimate gives ~3.0 GB/s — a 19 % increase — which is the one
number in this document I would want measured before committing to a 25 fps
build. Note also that both intermediate formats are *compressed* Novatek formats
(NRX12 raw, NVX2 YUV), which is itself evidence the SoC designers considered DDR
tight.

---

## 7. Ranked bottlenecks

At the shipped geometry **7680 x 2160**:

| # | candidate | number | ceiling @ 7680x2160 | tier | binding? |
|---|---|---|---|---|---|
| 1 | **Sensor driver mode clamp** | `VTS_base` 2314, `fps_base` 2500 | **25.00 fps** | **S** | **binds first** |
| 2 | **H.265 encoder** | **466 Mpix/s** measured (0.97 px/clk @ 480 MHz) | **25.2 fps** with substreams; 28.2 alone | **L** | **binds next — effectively tied** |
| 3 | MIPI CSI-2, 2 lanes of 4 | ~1296 Mbps/lane (inferred) | ~26.0 fps | I | close third |
| 4 | ISP IFE/IPE/IME | 450 MHz, 1 px/clk assumed | ~27.1 fps | I | fourth |
| 5 | Sensor silicon (RAW12) | published 48 fps @ 12-bit | 48 fps | ext | slack |
| 6 | SIE capture engine | 400 Mpix/s per SIE | 48.2 fps | S | slack |
| 7 | SIE input pixel clock | 150 MHz cap; sensor runs at 150 MHz | — | S | **at the limit**, but caps line rate only |
| 8 | DDR | >= ~2.5 GB/s demonstrated; width/rate unknown | not reached at 21 fps | I | slack |
| 9 | VPE warp / DCE dewarp | VPE 440 MHz (sub-path only); **DCE powered down** | n/a | L | **not in the path** |

**Which binds first:** the sensor driver's 25.00 fps clamp (#1), by 0.2 fps.
**Which binds next once that is lifted:** the H.265 encoder at 25.2 fps (#2) —
and unlike #1, #2 is a physical throughput wall with no patch around it. Lifting
#1 alone therefore buys **+4 fps (21 → 25)**, and nothing more.

Behind those, MIPI (#3) and the ISP (#4) sit within 8 % of each other. There is
no single dominant bottleneck at full resolution — **four independent limits all
land between 25 and 27 fps.** That is a designed-to-cost system, not an accident,
and it means *no* single change gets you past ~27 fps at 2160 rows.

---

## 8. Achievable frame rate vs. row count

Assumptions, all stated: encoder at the **measured** 466 Mpix/s with the two
substreams left running (107.9 ms/s reserved); sensor line rate fixed at
**57 870 lines/s** (PCLK pinned at the SIE's 150 MHz cap, HTS 2592 unchanged) with
`VTS >= rows + 8`, **which requires editing the mode table** (§2.4); ISP at
450 MHz, 1 px/clk (I). Width held at 7680.

| geometry | sensor (new mode) | encoder (466 Mpix/s) | ISP (450 MHz) | **achievable** | vs 60 fps |
|---|---|---|---|---|---|
| 7680 x 2160 | 26.7 fps (VTS 2168) | **25.0 fps** | 27.1 | **25 fps** | no |
| 7680 x 1440 | 40.0 fps (VTS 1448) | **37.6 fps** | 40.7 | **37 fps** | no |
| 7680 x 1080 | 53.2 fps (VTS 1088) | **50.1 fps** | 54.3 | **50 fps** | no |
| 7680 x 960 | 59.8 fps (VTS 968) | **56.4 fps** | 61.0 | **56 fps** | just short |
| **7680 x 896** | 64.0 fps (VTS 904) | **60.4 fps** | 65.4 | **60 fps** | **yes** |
| 7680 x 720 | 79.5 fps (VTS 728) | **75.1 fps** | 81.4 | **75 fps** | yes, comfortably |

**The encoder is the binding stage at every row count**, and it stays binding
because sensor, encoder and ISP all scale linearly with rows — the ranking never
changes. The sensor-driver clamp binds *only* at 2160 rows, and only because
`VTS_base` happens to sit there.

**The cost of trading vertical FOV for frame rate is therefore almost exactly
linear, and it is set by the encoder:**

```
max_fps  =  (1000 ms - 108 ms) / (7680 x rows / 466e6)  =  54 100 / rows      [substreams on]
max_fps  =   1000 ms           / (7680 x rows / 466e6)  =  60 700 / rows      [main stream only]
```

Sanity: 54 100 / 2160 = 25.0 ✓; 54 100 / 896 = 60.4 ✓.

**60 fps needs rows <= ~900** with the substreams running, or **<= ~1010** if the
substreams are disabled. 7680x896 @ 60 is the natural target; that is an **8.6:1**
letterbox, which for a pitch-wide soccer panorama costs almost nothing — the
discarded rows are sky and stand.

Two levers the brief did not consider:

- **Width is not free on the encoder.** Encoder cost is `w x h`. Cropping
  horizontally buys frame rate at exactly the same rate as cropping vertically —
  e.g. 5120x2160 gives 37.6 fps encoder-side. It buys nothing on the *sensor*
  (HTS is fixed), so it only helps once the sensor clamp is lifted.
- **Killing the substreams is worth 12 %** of the encoder budget for free
  (107.9 ms/s of 1000). That is +3.2 fps at 2160 rows and +8 fps at 896 rows.

---

## 9. The cheapest experiment, and the change that raises the limit

### 9.1 Cheapest confirmation — already done, and free

The encoder verdict rests on a measurement that **costs nothing and touches
nothing**: `/proc/hdal/venc/top` reports per-frame hardware time for three
streams of different sizes simultaneously. All four samples give 461-470 Mpix/s
(§5). Any competing theory of the bottleneck must explain why the encoder is
already 85 % duty-cycled at 21 fps. Re-run at will:

```sh
# read-only, one connection, no state touched
cat /proc/hdal/venc/top | grep 'TOP Codec'
cat /proc/hdal/venc/info | sed -n '/IN FRAME/,/OUT BS/p'
```

### 9.2 Cheapest *forward* experiment — one config write, no flash

**Set the main stream to 4 fps** (already in the live `GetEnc` range, so no patch
is needed) and re-read `/proc/hdal/venc/top`.

- **Predicted:** `hw` per frame stays at ~35.4 ms — unchanged — while total duty
  collapses from 85 % to ~26 %.
- **Why it is decisive:** it separates "per-frame pixel cost" from "scheduling /
  contention". If `hw` per frame is invariant to frame rate, the encoder cost is
  purely `pixels / 466e6` and the whole of §8 follows. If `hw` *drops* at low fps,
  something is contending (DDR is the obvious suspect) and §6 needs revisiting.
- **Cost:** one `SetEnc`, reversible by setting it back to 21. **It is a config
  change, so it is outside this session's read-only mandate — flagged as the next
  step, not performed.**

### 9.3 The specific change that raises the limit

Ranked by payoff per unit of risk:

| # | change | where | gets you |
|---|---|---|---|
| 1 | **Set `mode_basic_param[0]+0x18` (`fps_base`) and `+0x88` (`VTS_base`) together, plus regs `0x380a/0b` (rows) and `0x380e/0f` (VTS) in `os08c10_mode_1`** | `nvt_sen_os08c10.ko` `.data+0x18` / `+0x88` / `+0xdd0`, **and the `_slave` twin** | the only change that moves the sensor. For 896 rows: `0x380a/0b` = `0x0380`, `0x380e/0f` = `0x0388` (VTS 904), `VTS_base` 904, `fps_base` 6400 (= 57870/904 = 64.0 fps). |
| 2 | **Shrink the encoded frame to <= ~6.9 Mpix** (7680x896) | the geometry path in `ISF_PARAM_MAP.md` §6.2/6.4 — `param 0x1011` **and** the `0x1010` max-size ceilings, on all four path ids | 60 fps out of the encoder |
| 3 | **Keep `scl_size` == `in_size` == post-crop when changing geometry** | `ctl_ipp_int_ime_path_adj`, §4 | avoids the exact failure that killed builds 4913/4914 |
| 4 | Disable or shrink the two substreams | `VIDEOPROC_3` outputs | +12 % encoder budget, free |
| 5 | *(hardware)* wire the sensor's other 2 MIPI lanes | PCB | doubles link headroom — out of scope for firmware |

Items 1-3 **must ship together**. Item 1 alone gets clamped by the encoder at
25 fps; item 2 alone gets clamped by the sensor at 25 fps; item 2 without item 3
reproduces the 4913/4914 rejection verbatim.

**And the honest bottom line on the original question:** *"can this hardware be
pushed toward 60 fps at 7680x2160?"* — **No. 25 fps is the ceiling at 2160 rows,
and four separate limits enforce it within a 2 fps spread.** But the premise that
21 fps is a sensor timing wall is wrong: 21 is a policy number, ~4 fps of free
headroom sits above it, and **60 fps is genuinely reachable at 7680x896** — the
trade is vertical field of view, priced by the encoder at a flat
`fps = 54 100 / rows`.

---

## 10. What is still unknown

| gap | why it matters | what settles it |
|---|---|---|
| DDR width and data rate | the only stage in §7 without a hard number; sets whether 25 fps is safe | read the DDR controller ID registers via `devmem` (a *read*, but of raw MMIO — needs a decision on risk), or scope the DRAM clock |
| ISP pixels/clock | §4's 27.1 fps assumes 1 px/clk by analogy with the encoder | write a selector to `/proc/hdal/vendor/isp` (forbidden read-only) — or time a known-size IPP job |
| Where 400 Mpix/s / 150 MHz are *enforced* | `vie_chk_limitation` is an unimplemented thunk, `tge_chk_limitation` returns 0 | decompile the `ctl_*` consumers of the handle field at `+0x41C` in the kflow layer |
| `speed_param.data_rate = 198 000 000` | would pin the MIPI ceiling exactly instead of by analogy | find its consumer in the SIE/CSI PHY setup path |
| Minimum legal HTS for the OS08C10 | the one untried sensor lever — shortening HTS raises line rate without touching PCLK | OS08C10 full datasheet (only the product brief is public) |
| Whether 25 fps actually runs clean | the single cheapest real-world win (+19 %) | §9.2, then a 25 fps build with `drop` counters watched |

---

*Cross-reference: `ISF_PARAM_MAP.md` §6 (the geometry ioctls any resolution change
must carry), `FIRMWARE_PATCH_NOTES.md` §15 (supersedes its 20 fps / "no clamp"
account), `BRICK_POSTMORTEM.md` (why sensor `.ko` edits are the highest-risk class
of change on this device — items 1 and 3 of §9.3 are exactly that class).*
