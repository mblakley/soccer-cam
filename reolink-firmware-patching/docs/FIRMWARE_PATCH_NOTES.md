# Reolink Duo 3 PoE — Firmware Patch Notes

End-to-end record of reverse-engineering the firmware container and shipping
working patches for the Reolink Duo 3 PoE running stock firmware
**v3.0.0.4867_2505072124** (May 2025 build, board `IPC_NT15NA416MP`).

## Recommended daily-driver build

For **most users**: `build_bitrate_cap.sh stock.pak out.pak 20480` — HTTP
unlock + 20 Mbps bitrate cap, nothing else.

For **soccer-cam users (Mark)**: `build_netstate.sh stock.pak out.pak
20480 admin <password> <home-gateway-mac>` — adds an /etc/init.d/S99_NetState
daemon that toggles the master `Rec.enable` flag based on the gateway MAC.
At home → `enable=0`, no recording fires. Anywhere else (or cable
unplugged) → `enable=1` + `TIMING` all-on, continuous recording starts
within ~60 s of boot. End-to-end verified 2026-04-20: home boot → idle,
unplug + boot → recording starts, replug + boot → idle. Decision log at
`/mnt/sda/netstate/log` (rotates at 256 KB), readable via the HTTP
unlock at `http://<cam>/downloadfile/netstate/log`.

Both builds carry only the two patches that have been empirically
verified to be both functional AND consistent:

- HTTP `/downloadfile/` unlock (LAN downloads at full PoE wire-speed)
- Main-stream max bitrate raised from 12288 to 20480 kbps

Verified consistency at 7680×2160 @ 20 fps gop=1 across 3 back-to-back
65-second recordings (2026-04-20):

| metric | clip 1 | clip 2 | clip 3 |
|---|---|---|---|
| avg fps | 20.005 | 20.005 | 19.997 |
| jitter (σ) | 0.71 ms | 0.71 ms | 0.16 ms |
| dropped frames | 0 | 0 | 0 |
| 50 ms-cadence frames | 99.9% | 99.9% | 100% |

The fps patches (`build_fps_cap.sh`) are kept in the repo for completeness
and for any future tinkering, but **not recommended for daily use**:
running the encoder above its native 20 fps target at 16MP introduces
~20% frame drops with significant jitter. The full investigation that
established this is in section 3 below.

Two distinct goals were pursued and resolved in this session:

1. **HTTP download path** — fix the broken `cmd=Download` flow so soccer-cam
   can pull recordings at native LAN speed.
   **Result:** 0 → 86 Mbps (saturating the camera's PoE Ethernet).
   Baichuan, the previous fallback, runs at ~14 Mbps.

2. **Encoder bitrate cap** — lift the firmware-imposed 12 Mbps maximum
   bitrate so 16MP/8K recordings are less compressed.
   **Result:** 12 Mbps → 20 Mbps (proven 16.15 Mbps measured on a real recording).
   The 21+ Mbps ceiling is enforced by the encoder hardware/firmware and
   refuses higher values with `rspCode -13 "set config failed"`.

A third investigation was completed:

3. **Frame-rate cap (20 → 25 fps usable, full chain mapped)** — the
   surface-level cap is genuinely lifted but the recorded output stays at
   ~20 fps because the h.265 ASIC encoder is the real bottleneck at 16MP.
   Deeper tracing through the full videocap pipeline (kernel
   kflow_videocapture.ko ← userspace `device` binary ← Nvt52xAdapter.cpp)
   located the actual 20 fps hardcode:

   - **File**: `sections/app_extracted/device` (main userspace IPC binary)
   - **Function**: `Na_video_encoder_build_basic` in Nvt52xAdapter.cpp
     (Ghidra: `FUN_0048b630`)
   - **Site**: VMA `0x0048bb1c`, file offset `0x8bb1c`
   - **Instruction**: `movz w1, #0x14` (= load 20), encoded `81 02 80 52`
   - **Followed by**: `str w1, [x19, #0x2884]` which stores `fps` into the
     video-encoder config object
   - **Condition**: only executes for sensors matched by mask `0x1080c241`,
     which includes the OS08C10 (sensor type `0x26`)

   Downstream flow: `obj[+0x2884]` → `FUN_0047e230` passes it as `param_7` to
   `FUN_00488df0` → `cap_path[+0x34] = fps` → `FUN_00488af0` builds the frc
   fraction as `(fps << 16) | 1` and calls `hd_videocap_set(cap_path,
   HD_VIDEOCAP_PARAM_IN=0x80001016, &video_in_param)` → kernel
   `_isf_vdocap_do_setportstruct` case `0x80001016` copies `param_4[4..7]` to
   `ctx[+0xb8]` (= `HD_VIDEOCAP_IN.frc`). Any later fps request via
   `vendor_videocap_set(path, 0x80001024, &fps)` is clamped to `ctx[+0xb8]`
   in `_isf_vdocap_do_setportparam` case `-0x7fffefdc`, which prints
   `WRN:...could not greater than HD_VIDEOCAP_IN.frc(%d)` if you try.

   **Two minimal patches in `device` and `router` (build_fps_cap.sh)**:
   - `device` file offset `0x8bb1c`: `81 02 80 52` → `21 03 80 52`
     (`movz w1, #20` → `movz w1, #25`) — lifts the userspace HD_VIDEOCAP_IN.frc
     hardcode for the OS08C10 sensor mask
   - `router` file offset `0x6565c`: `80 02 80 52` → `20 03 80 52`
     (`movz w0, #20` → `movz w0, #25`) — lifts the 7680×2160 fps dropdown max
     in `FUN_00465584` so the web UI lets you pick 25
   - `router` FUN_004632b0 has 9 additional `mov w0, #0x14` sites that we
     also patch to 25; these raise the per-resolution fps caps for OTHER
     resolutions but are not strictly required for the 7680×2160 daily-driver

   **Flashed and tested (build 4888).** OS08C10 sensor demonstrably runs at
   25 fps after the patch (verified by frame-timing analysis: 74% of
   inter-frame gaps are exactly 40 ms = 1/25s cadence). The downstream
   pipeline forwards every frame. **However, the h.265 ASIC encoder cannot
   sustain 25 fps at 16MP** and silently drops ~20% of frames to fit its
   compute budget, producing ~19.83 fps in the recorded mp4.

   **Encoder bottleneck verified by bitrate test:** dropping the bitrate cap
   from 20 Mbps to 8 Mbps produced statistically-identical drop rates
   (74% / 73% on-cadence; 20% / 22% single drops). If drops were rate-limited
   the encoder would saturate the bitrate first; instead it leaves 27% of
   the budget unused and still drops. This is a hard ASIC pixel-throughput
   ceiling at ~330 Mpix/s (16.6 Mpix × 19.83 fps). Typical for a Novatek
   NT9856x marketed as "4K60" (~500 Mpix/s peak, lower sustained).

   **What the patch is still worth despite the encoder ceiling:** the
   sensor's per-frame exposure window shrinks from 50 ms (at 20 fps) to 40
   ms (at 25 fps), giving ~20% less motion blur on each retained frame.
   For sports/motion footage this is a real visible improvement even
   though the recorded fps stays around 20.

   **Per-resolution validator caps remain at 20 fps for sub-7680×2160 modes.**
   The 4096×1152 mode shows `frameRate: [20, 18, 16, ...]` because its cap
   is set by a *computed* csel branch in `FUN_004632b0` rather than a
   patchable literal — raising it would require non-trivial control-flow
   reverse engineering. Given the encoder ceiling above, doing so would only
   prove the obvious (lower-resolution input would be encoder-uncontended)
   and wouldn't unlock anything practically useful for the dual-sensor
   16MP product.

   Caveats / context:
   - Sensor driver `nvt_sen_os08c10.ko` exposes pclk = 150 MHz (not 198 as
     I initially mis-cited; the 198 MHz figure is a different speed_param
     field, likely the MIPI/ADC clock). At pclk=150 MHz with HTS=2592 and
     min VTS≈2170, max sensor fps at 4K is ~26.7 fps — so 25 fps is
     achievable but 30 is not without modifying the sensor PLL register
     table (risky).
   - All inspected Reolink products that ship the OS08C10 (Duo 3 variants,
     Elite W740) use bit-for-bit identical sensor driver configuration
     with base_FPS=25 and pclk=150 MHz. Reolink never configures this
     sensor above 25 fps in any product.
   - SIE input limit (`kdrv_sie_limit_98538` +0x04 = 150M) matches the
     pclk exactly, suggesting the SIE is sized for exactly 150 MHz of
     sensor input — no headroom without a kernel-side bandwidth patch.

The camera was never bricked. **Multiple flashes** total, all via the web
UI's manual upgrade button. No UART required.

---

## 1. Hardware / firmware

| Field | Value |
|---|---|
| Camera | Reolink Duo 3 PoE (16 MP dual-lens) |
| Board | IPC_NT15NA416MP, hardware B17B53916M_V1 |
| SoC | Novatek NT9856x (ARM64, dual core) |
| Linux | 5.10.168, Buildroot 2022.08 |
| Stock firmware | v3.0.0.4867_2505072124 (file `IPC_NT15NA416MP.4867_2505072124.Reolink-Duo-3-PoE.16MP.REOLINK.pak`) |
| Web UI | nginx with FastCGI to `cgiserver.cgi` on 127.0.0.1:9527 |

---

## 2. The PAK container

`.pak` is Reolink's firmware container — magic `0x32725913` ("PAK64" variant
in pakler nomenclature). Layout:

```
0x00..0x07    magic            u64 LE  (lower 4 = 0x32725913, upper 4 = 0)
0x08..0x0F    header CRC       u64 LE  (lower 4 = CRC32-variant, upper 4 = 0)
0x10..0x17    type             u64 LE  (observed 0x4b02 = 19202)
0x18 + i*0x48 section table    15 entries, each 72 bytes:
                               name[32] + version[24] + start_u64 + size_u64
0x18 + 15*0x48 = 0x450
                partition table (per-section /dev/mtdN map + flash offsets)
0x8c8         payload start (loader section)
EOF           after app section
```

**Important:** the section table has **15 entries** (8 used + 7 zero/empty).
The partition table maps each section to an MTD device:

| Section | mtd | flash offset | flash size |
|---|---|---|---|
| loader | mtd0 | 0x000000 | 0x040000 |
| fdt | mtd1 | 0x040000 | 0x040000 |
| atf | mtd2 | 0x080000 | 0x040000 |
| uboot | mtd3 | 0x0C0000 | 0x100000 |
| kernel | mtd4 | 0x1C0000 | 0x3C0000 |
| rootfs | mtd5 | 0x580000 | 0x800000 |
| ai | mtd6 | 0xD80000 | 0x700000 |
| app | mtd7 | 0x1480000 | 0xB00000 |
| para | mtd8 | 0x1F80000 | — |

Section payload formats:
- `loader`, `atf`, `ai` — opaque vendor blobs
- `fdt` — flat device tree (`d00dfeed`)
- `uboot` — u-boot binary
- `kernel` — uImage (legacy mkimage), uncompressed ARM64 Image
- `rootfs` — SquashFS xz, 256K block, busybox userland
- `app` — SquashFS xz, 256K block, Reolink camera application

`version.json` (inside `app`) lists every section and a `forbid_ol_up` flag.
For our firmware, `loader`/`fdt`/`atf`/`uboot` all have `forbid_ol_up=1`
— Reolink's online updater won't touch them.

---

## 3. The CRC algorithm — fully reverse-engineered

The header CRC at file offset 0x08 is **not** standard zlib CRC32. The
existing `vmallet/pakler` tool uses zlib semantics and gets a different
value than the camera computes — its repacked paks won't pass validation
on the Duo 3 PoE.

The actual algorithm was traced from the `upgrade` ELF inside `app`:

- `bc_gen_crc` is at VMA `0x4195b8`, 56 bytes:
  ```c
  uint64_t bc_gen_crc(uint64_t init, const char *data, uint64_t len) {
      while (len--) {
          init = TABLE[(init ^ *data++) & 0xff] ^ (init >> 8);
      }
      return init;
  }
  ```
- The 256-entry table at VMA `0x4540d0` is the standard zlib CRC32
  polynomial `0xedb88320`, but stored as 8-byte cells (upper 32 bits 0).
- **No init = 0xffffffff, no final XOR.** Caller controls both.

The verifier function (around VMA `0x41af50`–`0x41b088` in `upgrade`)
does:

```python
crc = bc_gen_crc(0, file[0x8c8:])                       # all payload bytes
crc = bc_gen_crc(crc, b"\x02" + b"\x00"*7)              # 8-byte type marker
crc = bc_gen_crc(crc, file[0x18 : 0x18 + 15*0x48])      # full section table
expected = u32 LE at offset 0x08 in the header buffer
if crc != expected: reject
```

**The camera reads exactly `0x8c8` bytes as header** (hardcoded). So the
first section payload **must** start at `0x8c8`. Pakler shifts payloads
by -4 bytes (drops the 4-byte zero pad before loader); even with the
right CRC algorithm, pakler's output corrupts the camera's view of the
section table because it reads from the wrong offset.

Standalone tool: [`reolink_crc.py`](./reolink_crc.py) — produces the
correct CRC and matches the stock pak's stored value `0x23b254c5`
exactly.

---

## 4. The verification path

Two binaries handle firmware updates:

- `app/upgrade` — long-running daemon spawned by `start_app`. Listens
  for IPC messages, downloads online updates, stages files, and execs
  `update` to actually flash.
- `app/update` — short-lived flasher. Invocation pattern from inside
  `upgrade`: `update 0 <pak_path> all <board_ver> [offline_fw] [board]`.

What we found, in priority order for "will a modified pak be accepted":

1. **App-side magic check (UNCONDITIONAL, accepts both magics):**
   `upgrade` at VMA `0x42c1b0` accepts `0x32725913` **or** `0x32725923`
   without any flag gating. Our pak has `0x32725913`. Always passes.

2. **App-side CRC check:** the `bc_gen_crc` algorithm above. We compute
   it correctly via [`reolink_crc.py`](./reolink_crc.py). Passes.

3. **Per-section CRCs:** the per-section validator at VMA `0x41f120`
   compares each section's `bc_gen_crc(init=0, payload)` against an
   **expected value loaded from a struct field, not from the .pak file**.
   We searched all variants of all 8 section CRCs in the entire pak —
   zero matches. The expected values come from the **online manifest**
   that Reolink's CDN serves alongside the .pak. Manual web-UI uploads
   skip this check entirely.

4. **u-boot signature check:** `uboot` binary contains
   `enable_secure_boot`, `efuse_signature_rsa_en`, `is_signature_rsa`,
   etc. RSA verification capability exists but is **gated by an eFuse
   bit**. Whether Reolink blew the fuse on production cameras is the
   one bricking risk we couldn't confirm without UART. Empirically,
   our two patched flashes booted fine — so on this unit at least, the
   fuse is not blown.

5. **ATF / loader:** strings only mention "secure" but no active
   verification functions. Not enforcing.

6. **Kernel modules:** no signed-module enforcement, no dm-verity.
   Once the kernel boots, the rootfs and app are unprotected.

The dispatch table for cgiserver's HTTP commands is in `.data` starting
at file offset `0x106f04`. Each entry is **80 bytes** (0x50): 32-byte
name, then 4 function pointers and 2 small integer flags. The `Download`
entry is at `0x108994` with main handler at VMA `0x471a14` and
"response_type" byte = `0xad` (173) — a value the response emitter
doesn't have a case for. That's the `cmd=Download` bug: even if you
call it correctly, the response emitter falls into a default branch
that writes nothing, producing the empty-reply behavior.

---

## 5. What we patched

### Patch v1 (build 4868) — limit_rate only

Inside `device` ELF in the app SquashFS, two copies of:
```nginx
location /downloadfile/ {
    internal;
    limit_conn one 1;
    limit_rate 1024k;
    alias /mnt/sda/;
}
```

Replaced `limit_rate 1024k;` (17 bytes) with `limit_rate 0;    ` (17
bytes — `0` means unlimited in nginx; trailing spaces preserve length).
Camera flashed and rebooted cleanly. **But this alone did nothing**
because `internal;` keeps the location reachable only via FastCGI
`X-Accel-Redirect`, which nobody was generating since `cmd=Download`
is broken.

### Patch v2 (build 4869) — comment out `internal;`

Same-length 146-byte block replacement. Both `/downloadfile/` blocks
become:
```nginx
location /downloadfile/ {
           #internal;
            limit_conn one 1;
            limit_rate 0;    
            alias /mnt/sda/;
}
```

The `#internal;` line is a valid nginx comment (whitespace + `#`),
making nginx skip it. The location is now externally accessible.

### Tradeoffs of v2

- ✅ Direct GET from `/downloadfile/<relative-path>` returns the file at
  ~86 Mbps with no auth, no CGI overhead. Confirmed 71 Mbps in a single-stream
  download of a 195 MB recording in 22 s.
- ⚠️ **No authentication on this path.** Anyone on your LAN who can
  reach the camera and guess a recording filename can download it. The
  filenames are obscure enough to be hard to guess but it's not a
  security boundary. Don't expose the camera to untrusted networks.
- ⚠️ `limit_conn one 1` is still in place — one concurrent download per
  source IP. Sequential downloads work fine; parallel from the same
  client will queue.
- ⚠️ Touches `/downloadfile/` only. `/playback/` still has `internal;`,
  so RTMP playback flow is unchanged.

### Patch v10 (build 4876) — bitrate cap PROVED

Single-byte-pair patch in `router` at file offset `0x6351c`:

```
before: 0b 00 86 52   ; mov w11, #0x3000   (12288 kbps = stock max)
after:  0b 00 8c 52   ; mov w11, #0x6000   (24576 kbps target)
```

`router` (not `device`) owns the encoder capability table. Source file is
`bc_cfg.cpp`; the function is `FUN_004632b0` which builds the per-resolution
cap struct that ends up in the API's `range.Enc[*].mainStream.bitRate`.

After flashing, the API range gained `24576` (replacing `12288`) and the web
UI dropdown showed `24576` as a selectable max. **However, attempting
`SetEnc bitRate=24576` returned `rspCode -13 "set config failed"`** — the
encoder hardware/firmware refused. Stream fell back to ~7 Mbps and preview
went to "Fluent" until a valid bitrate was re-set.

This is the patch that proves the patch site is correct; not the daily
driver.

### Patch v11 (build 4877) — 16 Mbps (works)

Same offset, `0b 00 88 52` (`mov w11, #0x4000` = 16384). `SetEnc bitRate=16384`
succeeds. Preview stays "Clear". First confirmed working bitrate above stock.

### Patches v12-v14 (builds 4878-4880) — binary-search the encoder ceiling

Same single-byte patch at `0x6351c`, parameterized by
`builds/build_bitrate_cap.sh`:

| build | kbps | result |
|---|---|---|
| 4877 | 16384 (16 M) | ✅ accepted |
| 4878 | 18432 (18 M) | (untested) |
| 4879 | **20480 (20 M)** | ✅ accepted — **daily driver** |
| 4881 | 21504 (21 M) | ❌ `rspCode -13` |
| 4880 | 22528 (22 M) | ❌ `rspCode -13` |
| 4876 | 24576 (24 M) | ❌ `rspCode -13` |

Encoder ceiling is in `(20, 21)` Mbps for 16MP/h265. We accept **20 Mbps as
the daily-driver value** — a 67% increase over stock with zero side effects.

### Patch v17 (build 4885) — fps dropdown lift (cosmetic only)

Bitrate-20-Mbps patch + single-byte change in `router::FUN_00465584` at
file offset `0x6565c`:

```
before: 80 02 80 52   ; mov w0, #0x14   (= 20)
after:  20 03 80 52   ; mov w0, #0x19   (= 25)
```

`FUN_00465584` builds the 9-entry main-stream fps array `[20, 18, 16, 15, 12,
10, 8, 6, 4]` via a sequence of 9 `mov w0, #N` instructions at file offsets
`0x6565c .. 0x656d4`. Patching the first slot to 25 (or 30 via `c0 03 80 52`)
shifts position-0 in the API range.

After flashing, the API showed `frameRate: [30, 25, 18, 16, 15, 12, 10, 8, 6, 4]`
in `range.Enc[0]`. SetEnc accepted `frameRate=30` without error.

**BUT the actual encoder ignored the requested fps and continued to encode at
20 fps.** Verified via ffprobe on a real recording:

```
nb_frames     = 2145
duration      = 107.666 s
avg_frame_rate = 19.92 fps      ← still 20 fps
```

The lower-resolution profile (4096×1152) caps natively at 20 fps too. So:
**20 fps is a real Duo 3 hardware ceiling.** The 25/30 fps paths visible in
firmware are for single-sensor 1080p models that share the same code base.
**Do not flash the fps patch as your daily driver** — it only lies in the
dropdown without delivering frames.

The bitrate-only patch (build 4879) is the recommended daily build.

### Patch v20 — free-space reserve (mid-game truncation fix)

**Symptom.** On a full SD card the camera lost the *last* segment of a game.
The sub-stream (`RecS09`, ~42 MB) kept writing while the main stream (`RecM09`,
~780 MB per 8K segment) stopped — proving it was a free-space starvation, not a
power or motion-trigger issue.

**Root cause.** `libStorageFileManager.so :: Get_storage_space` reserves a fixed
**500 MiB** of headroom. When the just-in-time overwrite logic runs in the async
`Overlap_thread`, it frees space only down to that 500 MiB floor — which is
smaller than one 8K main segment (~780 MB). So `Create file` for the main
segment fails on `ENOSPC`, the write path has no free-then-retry, and the
segment is dropped. The 42 MB sub segment still fits under the floor, so it
continues — exactly the asymmetry observed.

**Patch.** Lift the reserve to comfortably exceed a segment. Single AArch64
instruction at file offset `0x44788` in `libStorageFileManager.so`:

```
before: 00 e8 a3 d2   ; movz x0, #0x1f40, lsl #16   = 0x1f400000 =  500 MiB
after:  a0 00 c0 d2   ; movz x0, #0x5,    lsl #32   = 0x500000000 = 20 GiB
```

`builds/build_soccercam_v2.sh` parameterizes the reserve: it encodes
`<reserve_gb> * 2^30` as a single `movz x0, #imm, lsl #sh` (so the value must be
a clean `movz` immediate — 16/20/32 GiB all work) and `assert`s the stock
`d2a3e800` bytes before patching.

This single byte-patch is the whole fix: the camera's own overwrite recycler
frees space *down to this reserve floor* (see root cause above), so raising the
floor to 20 GiB makes the firmware itself maintain ~26 segments of headroom,
per-segment, with no further work. An earlier approach added a userspace
`S98_SdKeep` daemon that polled free space and deleted the oldest day-dirs
proactively; once the reserve floor was corrected that daemon became redundant
(and coarser-grained than the firmware's per-segment recycler), so it was
**removed**. It only ever did anything the recycler didn't when overwrite was
*disabled* — and the soccer-cam config records with `overwrite=1`.

Note the byte order: the instruction word is little-endian in the file, so the
stock `movz x0,#0x1f40,lsl#16` (`0xd2a3e800`) appears as `00 e8 a3 d2`.

---

## 5b. The encoder cap architecture (PROVEN)

The complete data flow for the GetEnc range API:

```
HTTP /cgi-bin/api.cgi?cmd=GetEnc&action=1&token=...
       │
       ▼
cgiserver.cgi   (cgi_enc.cpp)
   FUN_00444c48 (cgi_cmd_get_enc) — state machine, sends 3 IPC msgs:
       │
       ├── MSG_CFG_ENC_DEF_GET    (0x8b2)  → 268-byte default-cfg struct
       ├── MSG_CFG_ENC_GET        (0x8ae)  → current cfg
       └── MSG_CFG_ENC_TABLE_GET  (0x8b1)  → 10628-byte (=0x2984) range table
       │
       ▼
Reolink IPC bus → router (the actual cap owner)
       │
       ├── on_enc_def_get  router::FUN_0041b114  → returns 268-byte struct
       │   from a stored vtable lookup. Holds CURRENT scalar values
       │   (channel + 23 fields per stream).
       │
       ├── on_enc_table_get router::FUN_0041a780  → memcpy 0x2984 bytes
       │   from the cached table at *(ctx + 0x48) + 0x4240 + 0x28.
       │   This is the table the GetEnc range comes from.
       │
       ▼
The 0x2984 cached table is BUILT by:
       router::FUN_004632b0  (~6 KB body, in bc_cfg.cpp)
           - branches by resolution code
           - writes per-resolution scalar caps (max_fps, max_bitrate, etc.)
           - calls FUN_00465584 for the fps array
           - calls FUN_00465bc4 for the reduced-fps array (need_reduce_fps=1)

       Key writes inside FUN_004632b0:
           file 0x6351c : mov w11, #0x3000  ← max bitrate (12288, OUR PATCH SITE)
           file 0x637fc..0x64384 : 9 sites of mov w0, #0x14   ← max-fps fields
                                                                (NOT the array)

       Key writes inside FUN_00465584 (the actual fps array):
           file 0x6565c : mov w0, #0x14   ← array[0] (= 20 fps, OUR FPS PATCH)
           file 0x65664 : mov w0, #0x12   ← array[1] (= 18)
           file 0x6566c : mov w0, #0x10   ← array[2] (= 16)
           file 0x65674 : mov w0, #0xf    ← array[3] (= 15)
           file 0x6567c : mov w0, #0xc    ← array[4] (= 12)
           file 0x656bc : mov w0, #0xa    ← array[5] (= 10)
           file 0x656c4 : mov w0, #0x8    ← array[6] (= 8)
           file 0x656cc : mov w0, #0x6    ← array[7] (= 6)
           file 0x656d4 : mov w0, #0x4    ← array[8] (= 4)
       │
       ▼
SetEnc (MSG_CFG_ENC_SET, 0x8ad) handler is also in router:
   router::FUN_00427f50  — validates the 268-byte payload, then calls
   router::FUN_00427de8  which makes a vtable call (*p_enc + 0x28)()
                          to actually apply the new config.

   That vtable call is the rejection point. Returns nonzero on
   unsupported values (e.g. bitrate > ~20 Mbps for 16MP). cgi sees the
   nonzero response code and reports `rspCode -13 "set config failed"`.

   No `cmp w_, #0xNNNN` against a hardcoded bitrate exists in any of
   {router, device, recorder, cgiserver.cgi}. The cap is computed
   dynamically inside the encoder layer (likely the kdrv_h26x.ko kernel
   module based on resolution × fps × quality factor).
```

Key facts established by static analysis:
- Stock firmware does have 25/30 fps code paths (confirmed in `FUN_004632b0`
  branches on resolution codes 0x28, 0x48, etc.) — but the Duo 3 doesn't
  expose those resolution codes via its sensor configuration.
- Each app binary has its own copy of the dvr.xml flag globals in `.bss`,
  populated by a 432-call dispatch loop in each binary's `FUN_0042b3d0`
  equivalent. The recorder binary parses the values but does not visibly
  read them — they're consumed by other binaries via IPC NOTIFY.
- Patching `device` (for v5/v8) had no effect on the API range because the
  range source is `router`, not `device`. **Lesson: the encoder cap lives in
  router/bc_cfg.cpp, not device/anything.**

---

## 5c. Power-cut recording recovery (`recover_mp4` + Helix AAC)

The camera is PoE-powered with no battery, so pulling power mid-game leaves the
in-progress clip **without a `moov`** — and stock firmware discards any clip it
can't index. `recover_mp4` (a static aarch64 binary added to the comprehensive
build, run at boot by `S35_RecRecover`) rebuilds the index in place so the clip
becomes a normal, downloadable recording.

### Container layout (RE'd from a good recording)

The camera writes fragmented-on-close MP4: `ftyp` + a `skip` placeholder (a
~257 KB hole reserved at the front for the `moov`) + `mdat`. The `moov` is
written into that front hole only at clean close — so a power-cut file has the
`skip` hole still empty and no `moov` anywhere. Video is `hvc1` with
out-of-band `hvcC` (VPS/SPS/PPS live in the `moov`'s `stsd`, not the mdat).
Inside `mdat` the stream is strictly interleaved **V-A-V-A…**: a video chunk
(length-prefixed HEVC NALs) then an audio chunk (raw AAC-LC frames, **no** ADTS
syncword and **no** length prefix), each audio chunk starting exactly where the
preceding video chunk ends (verified: 35/35 chunks, zero slack). A small
unreferenced padding hole trails each audio chunk before the next video chunk.

### Video recovery

A conservative NAL-chaining walk reconstructs the video sample table from the
mdat alone: it only accepts a position as a video sample if a 4-byte length
prefix points to a valid NAL whose successors also chain, so interleaved audio
bytes can never be mislabeled as video (the walk *resyncs* past them — and those
skipped ranges are exactly the audio chunks, reused below). Codec config and box
templates (`mvhd/tkhd/mdhd/hdlr/vmhd/dinf/stsd`) are copied verbatim from a
reference good recording on the card; the rebuilt `stts/stsz/stsc/stco/stss`
plus those templates are appended as a fresh `moov`. The mdat bytes never move,
so `stco` offsets stay valid. **Validation:** on a moov-stripped good clip the
recovered video sample table is byte-identical to the original (432/432 samples,
0 size mismatches) and decodes with zero ffmpeg errors.

### Audio recovery (Helix AAC)

Raw AAC-LC has no frame delimiter, so to rebuild the audio `stsz` you must find
each frame boundary — which means actually parsing each frame. We link the
**Helix AAC decoder** (RPSL; the Arduino fork's pure-C `-DARDUINO` math path
cross-compiles cleanly for aarch64 with three flat-memory compat stubs). For
each audio chunk (the V-A walk's resync gaps), `AACSetRawBlockParams(1ch,
16000, LC)` then a loop of `AACDecode`; the bytes consumed per call **is** that
frame's size. The padding hole trailing each chunk decodes to a degenerate
1-byte element (which Helix still reports as `outputSamps=1024`), so frames are
filtered by plausible size (a real 1024-sample frame here is 218–315 B; spec cap
768 B) + stream params; the first failing frame ends the chunk (raw AAC can't
resync). A second `soun` trak (mp4a+esds copied from the reference) carries the
rebuilt audio. **Validation gate** (`recover/helix/aac_split_test.c` +
`verify/test_recover_mp4.sh`): the splitter reproduces a reference clip's audio
`stsz` byte-for-byte (539/539 frames) and the recovered audio PCM is
**bit-identical** to the original.

### Timing — derive from the audio clock, not a fixed FPS

The lost `moov` held the exact per-frame deltas. The camera's *recorded* rate
varies with exposure (a test clip measured **12.5 fps**, not the configured 20),
so a fixed-FPS guess desyncs A/V. Instead, when audio is recovered, video frame
spacing is set to `audio_duration / N_video_frames` — self-calibrating, A/V
stays in sync, and it matches the original wall-clock duration. Falls back to
20 fps only when no audio was recovered (video-only build / corrupt audio).

### Power-cut truncation

A power-cut file's `mdat` box header still declares its original (pre-cut) size,
so a player looks for `moov` past the real data ("moov atom not found").
`recover_mp4` rewrites the `mdat` size to the actual content length and
`ftruncate`s before appending the `moov`. Best-effort throughout: a partial
trailing frame is dropped (decoder underflow), a corrupt audio chunk loses only
that chunk's sound, and an unparseable clip is **left in place, never deleted**.
**Validation:** a clip with 1.3 MB chopped off the tail recovers to 412 video +
510 audio frames, video duration == audio duration, zero decode errors.

### Why on-camera (not on the PC)

The PC pipeline already detects+repairs corrupt-but-complete segments after
download, but a power-cut clip the *camera* discards never reaches the PC. Doing
the rebuild at boot, in place, under the original `RecM09…` name (end-time
renamed to the recovered duration so the camera's own duration check passes)
means the clip re-indexes as a normal `/downloadfile/` recording and flows
through the existing pipeline unchanged.

### Memory: mmap, not load — the camera has ~240 MB RAM

RE'd from the running camera (`/proc/meminfo` over a temporary debug shell):
**`MemTotal` ≈ 240 MB, no swap**, while a main-stream segment is **~790 MB**. The
first cut of `recover_mp4` `malloc`+`fread`-ed the *whole* orphan **and** the
*whole* reference (~790 MB–1.6 GB) — guaranteed OOM on a full-size clip; it only
ever "worked" on the small ~15–20 MB clips. So it now **`mmap`s** both files
(demand-paged; clean, file-backed pages the kernel reclaims under pressure) and
reads only the reference's `moov`. Peak resident drops from ~1.6 GB to a small
sliding window.

**On-camera validation** (the 240 MB box, via the debug shell): the mmap binary
run on a real 790 MB recording moved `MemFree` by ~184 KB (vs. the old code's
OOM); and a real 790 MB moov-less orphan recovered cleanly — `5993 video + 4691
audio frames`, 50 KB `moov` appended, "recovery OK", and the result re-indexes
with a valid `moov`. The qemu gate still passes byte-exact, so the mmap change is
correctness-neutral.

---

## 5d. Recording control & the home-boot "stub" (netstate)

The soccer-cam build records continuously — master `Rec.enable=1` + a 24/7
all-on `TIMING` schedule (not motion-triggered) — and the `S99_NetState` daemon
only ever *disables* recording, and only once it has positively confirmed the
**home** gateway MAC. **FAIL-ENABLED is the rule:** the camera boots recording,
and every failure or ambiguity (no link, no DHCP, no/unknown gateway, API error,
timeout) leaves it recording, so a game is never missed.

### The "stub", and why a userspace daemon can't fully prevent it

On a home power-on the camera writes a short (~4 s) segment before the daemon can
stop it. That is structural, not a daemon bug — from the decompiled boot order:

```
rcS -> /etc/init.d/S??*  (lexical order)
  S25_Net      eth0 up, STATIC_IP 192.168.0.3   <- no DHCP/gateway yet
  start_app:
     ./router &      (config owner; feeds /dev/watchdog after handoff)
     ./device &      (starts udhcpc -> DHCP/default gateway appear HERE)
     ./recorder &    (writes the boot segment)
     ... cgiserver.cgi   (HTTP API — comes up LAST)
```

The home/away signal (the gateway MAC) does not exist until `device` runs
`udhcpc`; `recorder` starts immediately after; and the HTTP API the daemon uses
to flip `Rec.enable` isn't up until later still. So any API-driven daemon can
only disable recording *after* it has already begun → the home-boot stub.

### Plan A (shipped): record-then-delete — effectively stub-free

We don't stop the stub from being *written*; we remove it right after, which is
sufficient for the soccer-cam use case:
- `INIT_GRACE` is short (5 s): the daemon leans on `wait_for_api` for readiness
  instead of a fixed pre-sleep, so it disables as soon as the API answers — the
  single biggest cut to the stub window.
- `S99_NetState` **v2** deletes the residual stub (`clean_home_stubs`: any
  `Mp4Record` file with mtime ≥ this boot while confirmed home; today's and,
  across midnight, yesterday's dir only — never older game footage).
- The daemon latches state only on a *successful* `SetRecV20`, and retries
  otherwise, so a transient API failure can never strand a field camera disabled.

Net effect: nothing lingers on the card or reaches the pipeline (the soccer-cam
runt filter is a second backstop). Costs vs. never-writing-it: a few seconds of
wasted SD write per home boot, a brief window where the stub exists, and reliance
on the daemon running — but if it fails, recording stays on (the safe direction).
**This is the shipped default.**

### Recording-config facts (constrain any deeper fix)

- `recorder` receives its record-enable over IPC (`MSG_CFG_REC_NOTIFY = 0x812`);
  it does **not** read `rec.cfg`, so editing `rec.cfg` on disk is a no-op.
- `router` owns `rec.cfg` under `/mnt/para`, and it is **AES-encrypted**.
- `recorder` is **not** a `/dev/watchdog` feeder (router is), so skipping or
  delaying `recorder` is watchdog-safe.
- HTTP `/downloadfile/` is nginx static-serve baked into `device`, so downloads
  work even if `recorder` never starts.
- There is **no arbitrary-file SD web UI**: runtime files under `/mnt/sda/...`
  are placed by **pulling the microSD card**; config is otherwise baked at
  build time.
- **There is no shell on the camera.** `S25_Net` ends with a bare `telnetd`
  line, but the busybox in this firmware is built **without the `telnetd`
  applet** (327 applets, none named `telnetd`), so that line fails silently and
  port 23 never opens — verified with a port scan against a running camera.
  busybox *does* include `tcpsvd`, `inetd` and `sh`, so a shell service can be
  added in a custom rootfs build if you need one; nothing here ships that.

### Plan B (deferred, riskier): firmware record-at-home gate — *never writes* the stub

The only way to make the stub never exist (not "written then deleted") is to
decide home/away **before** `recorder` starts and skip launching it at home,
while staying fail-enabled. It's higher-risk: it edits the boot-critical
`start_app` launch path (soft-brick if botched; the Duo 3 PoE UART recovery path
is uncharacterized), so it must be bench-validated on a spare camera before any
field use. A working draft exists on the (unmerged) `firmware/reolink-record-at-home-gate`
branch — `builds/build_recordgate.sh` + `runtime/recordgate/start_app_gate.template`
— but is **pre-hardware-validation** and intentionally NOT in the shipping builds.

**Route A — recommended (deterministic, no binary patch).** Replace `start_app`'s
`./recorder &` with a backgrounded gate that bounded-waits (~15 s) for the
default-gateway MAC and starts `recorder` *only if not home*:

```
home MAC confirmed                              -> recorder never starts -> ZERO segment
no link / field / unresolved / timeout / error  -> ./recorder &          -> records
```

Home MAC(s) are baked at build time (auto-detected from the build host's own
gateway — the build PC is on the home LAN). `router` (the watchdog feeder) starts
before the gate and the gate is backgrounded, so the wait can't trip the watchdog.

**Required refinement before shipping Route A:** add a carrier/link short-circuit
— if `eth0` has no carrier, start `recorder` immediately (no network to classify,
so no reason to wait). Without it, a field boot with no cable eats the full ~15 s
timeout before recording (missed-kickoff risk). With it, the wait only applies
when a link is up but the gateway isn't resolved yet (fast at home and at a field
router alike). Also tune the timeout to the *measured* home DHCP/ARP-ready latency.

**Route B — alternative (lower brick-risk, NOT deterministic).** Leave `recorder`
running but byte-patch it to honor an `access("/mnt/para/no_record")` flag at
record-start (app squashfs only; a bad patch just records normally). Keeps in-app
playback at home, but the flag-arm vs. record-start race means a
home-boot-after-field can still write one short segment (dropped by the runt
filter) — so it does *not* fully close the gap on its own.

**Rejected (fail-DISABLED — do not use):** patching `router`'s boot `Rec.enable`
notify to 0 (no boot-time re-enabler exists, so a failure leaves the camera not
recording). Shell-editing `rec.cfg` is also a no-op (enable arrives via IPC and
`rec.cfg` is AES-encrypted — see "Recording-config facts" above).

**Known limitation (acceptable for a PoE camera).** Route A means no `recorder`
process at home → no in-app playback / Baichuan replay there (HTTP
`/downloadfile/` downloads still work). A home→field move *without a reboot*
wouldn't auto-start recording — but a PoE camera loses power when moved and
reboots, so the gate re-evaluates at the field.

**Hardware-validation checklist** (Plan B ships only when all pass on a spare camera):
- no cable / power-only injector (no DHCP) → records
- foreign gateway (phone hotspot / 2nd router) → records
- home gateway MAC → no `Mp4Record` segment
- gate script disabled / errored → records
- home cold-boot → box stays up >10 min (no watchdog reboot)
- field cold-boot → records with full pre-roll (no clipped kickoff)
- HTTP `/downloadfile/` of an existing clip works with `recorder` suppressed
- re-flash stock `.pak` → clean revert

---

## 6. Toolchain (committed under `reolink-firmware-patching/`)

All scripts run from WSL Ubuntu when they need Linux utilities
(`unsquashfs`, `mksquashfs`). Set up credentials once by copying
`camera.env.example` → `camera.env` and filling in CAMERA_IP / USER /
PASS. All runtime and verify scripts source `_camera_env.sh` which
picks these up.

### Pak container toolchain (`pak/`)
| File | Purpose |
|---|---|
| `pak/pak.py` | Low-level parse / extract / inspect. Standalone CLI: `python pak.py <pak>` shows section table and probes the checksum field. |
| `pak/reolink_crc.py` | Standalone CRC compute/patch. `python pak/reolink_crc.py compute <pak>` prints both stored and freshly-computed CRCs. |
| `pak/pak_repack.py` | Clean PAK repacker. Preserves the exact byte layout the camera's verifier expects (first section at `0x8c8`, full 15-entry section table, correct CRC). Usage: `python pak/pak_repack.py <stock.pak> <out.pak> <section_name> <new_payload.bin>`. |
| `pak/extract.py` | One-shot extractor that splits a `.pak` into `sections/<idx>_<name>.bin` files. |

### Flash-patch builders (`builds/`)
| Script | What it builds |
|---|---|
| `builds/build_http_unlock.sh` | HTTP `/downloadfile/` unlock. `sudo bash builds/build_http_unlock.sh <stock.pak> <out.pak>`. |
| `builds/build_bitrate_cap.sh` | Parameterized bitrate-cap lift (includes HTTP unlock). `sudo bash builds/build_bitrate_cap.sh <stock.pak> <out.pak> <kbps>`. Recommended `<kbps>`: 20480. |
| `builds/build_netstate.sh` | + auto-toggle recording daemon (v1). `… <kbps> <user> <pass> <home_mac> [more]`. |
| `builds/build_soccercam_v2.sh` | + free-space reserve (Patch v20 truncation fix) + netstate **v2** (stub cleanup). `… <kbps> <user> <pass> <reserve_gb> <home_mac> [more]`. |
| `builds/build_soccercam_comprehensive.sh` | + boot-time power-cut recovery (`recover_mp4` + `S35_RecRecover`, video + best-effort AAC). `… <kbps> <user> <pass> <reserve_gb> <home_mac> [more]`. |
| `builds/build_roi_qp.sh` | Encoder ROI / per-region QP bias, driven per game from a config file on the SD card (§16). `bash builds/build_roi_qp.sh <base.pak> <out.pak> [roi.conf]`. `rootfs`-only, so it layers on any of the above. **Built, not proven on hardware.** |
| `builds/BUILD_LOG.md` | Artifact tracker: each built `.pak`'s sha256, CRC, and exact contents. |

Each builder `assert`s the stock byte fingerprint at every patch site before
writing, so a wrong firmware version fails loudly with the offending offset.

Only `build_roi_qp.sh` additionally asserts that `loader`, `fdt`, `atf`,
`uboot`, `kernel`, `ai` and `app` are byte-identical to the base pak, deleting
its output on any difference. The other builders rely on `pak_repack.py` only
touching the sections it is handed, which is a reason to believe the property
rather than a guard that enforces it — they should be back-filled with the same
check (see `ENCODER_ROI_QP.md` §8).

The fps-dropdown patch was investigated and rejected as non-functional (it
only lies in the dropdown — the encoder clamps to 20 fps at 16MP regardless).
See section 11 for why. No fps patch builder is committed.

### Power-cut recovery (`recover/`)
| File | Purpose |
|---|---|
| `recover/recover_mp4.c` | Static aarch64 reindexer (§5c). Rebuilds video + best-effort audio `moov` from a moov-less mdat; no runtime deps. Build: `aarch64-linux-gnu-gcc -O2 -DNDEBUG -static` (`-DARDUINO` + Helix for audio, or `-DNO_AUDIO`). |
| `runtime/recover/S35_RecRecover` | Boot init script: runs `recover_mp4` on each orphan before the camera's scan; **never deletes** a recoverable clip. |
| `recover/helix/` | Helix AAC decoder integration — compat stubs + `aac_split_test.c`; the RPSL source is fetched locally, not committed (see `recover/helix/README.md`). |

### Runtime API scripts (`runtime/`) — no firmware flash needed
| Script | What it does |
|---|---|
| `runtime/set_exposure.sh <mode> [shutter] [gain]` | Set ISP exposure mode via `SetIsp`. Modes: `auto`, `antismear`, `lownoise`, `manual`. |
| `runtime/check_isp.sh` | Print current ISP state (exposure/shutter/gain/etc.). Use to confirm persistence after reboot. |
| `runtime/probe_isp.sh` | Dump full GetIsp action=1 response (state + ranges). Use for discovery. |
| `runtime/roiqp/S37_RoiQp` | Init fragment (needs the §16 flash): reads `/mnt/sda/soccercam/roi.conf` and applies the encoder ROI window. Fail-closed — a bad config leaves the encoder at stock. |
| `runtime/roiqp/roi.conf.example` | The per-game ROI config format, commented. |

### Verification (`verify/`)
| Script | What it checks |
|---|---|
| `verify/dump_encoder_config.sh` | Dump GetEnc action=0 + action=1. Confirms a patch changed the advertised range. |
| `verify/test_setenc.sh <kbps>` | Fire SetEnc at a specific bitrate. Use to find the encoder ceiling via binary search. |
| `verify/get_performance.sh` | Poll GetPerformance to watch live codec bitrate, CPU, net throughput. |
| `verify/fetch_and_analyze.sh [tag]` | Download latest recording via the unlocked HTTP path + ffprobe analysis. **The end-to-end validator** — proves what the encoder actually emits. |
| `verify/test_recover_mp4.sh <good_recording.mp4> [chop_bytes]` | Build `recover_mp4` + round-trip a recording through clean-orphan and power-cut-orphan recovery; asserts byte-exact tables, bit-identical audio PCM, and clean decode. **The recovery correctness gate** — run before trusting a comprehensive build. |
| `verify/roi_qp_heatmap.py <before.mp4> <after.mp4>` | Per-64×64-block detail-energy ratio between two recordings, rendered as a PNG. The A/B measurement for the ROI window (§16) — and the test that settles whether its coordinates are pixels or CTUs. |

### External dependencies
- **WSL Ubuntu** 24.04 with `squashfs-tools` (`sudo apt install squashfs-tools`).
- For the **comprehensive build**: `gcc-aarch64-linux-gnu` (cross-compiles
  `recover_mp4`), plus `qemu-user-static` + native `ffmpeg` to run
  `verify/test_recover_mp4.sh`. AAC audio recovery additionally needs the Helix
  source fetched per `recover/helix/README.md` (RPSL; not committed — the build
  falls back to `-DNO_AUDIO` video-only if absent).
- `aarch64-linux-gnu-binutils` for objdump/readelf when investigating
  binaries (not needed for the committed builders).
- **ffmpeg/ffprobe** for `verify/fetch_and_analyze.sh`. On Windows, a
  WinGet install works; the script detects WSL paths and translates.
- **Ghidra 11.4 PUBLIC** is only needed if you want to repeat the
  reverse-engineering from scratch. Investigation-only Ghidra Jython
  scripts are NOT committed — they were one-offs. The patch offsets
  and byte recipes in this document are the durable output.

### Stock pakler vs `pak_repack.py`
`vmallet/pakler` produces mismatched CRCs and shifts section payloads
by 4 bytes. Its output is rejected by the Duo 3 verifier. `pak_repack.py`
fixes both issues and produces byte-identical round-trips of stock paks.
Use `pak_repack.py` for production; `pakler` only for archaeology.

---

## 7. How to build a patched pak from scratch

```bash
# 1. Download the stock .pak from Reolink's portal.
# 2. Copy camera.env.example -> camera.env and set CAMERA_IP / USER / PASS.
# 3. Run the relevant builder under WSL as root:

# HTTP download unlock only:
sudo bash builds/build_http_unlock.sh stock.pak out.pak

# HTTP unlock + bitrate cap lift (daily driver):
sudo bash builds/build_bitrate_cap.sh stock.pak out.pak 20480

# Full soccer-cam build (truncation fix + power-cut recovery + audio):
#   needs gcc-aarch64-linux-gnu, and recover/helix/ESP8266Audio for audio.
bash builds/build_soccercam_comprehensive.sh stock.pak out.pak 20480 admin PASS 20 aa:bb:cc:dd:ee:ff
```

Each builder asserts that the expected stock byte sequence is present
before patching. If Reolink changes the firmware internals, the
assertion fires and no output is written — you'll know to re-investigate
rather than silently producing a bad pak.

The pipeline each builder runs:
1. Extract `app` section from stock pak via section table parsing.
2. `unsquashfs` the app section.
3. Same-length byte-replace(s) in the targeted ELF(s) inside `app`.
4. `mksquashfs -comp xz -b 262144 -no-exports -all-root -mkfs-time 0
   -all-time 0` to produce a deterministic new app squashfs.
5. `pak/pak_repack.py <stock> <out> app <new_app.bin>` — copies the
   stock header byte-for-byte, swaps the app section payload, rewrites
   the section-table entry, recomputes the Reolink CRC, writes the result.

---

## 8. How to flash

1. **Keep the stock `.pak` somewhere safe.** It's the recovery artifact.
2. Open the camera's web UI → Settings → Maintenance → Local Upgrade
   (label varies). Direct connection to a switch you control beats
   doing this through the production network.
3. Select the `*_patched.pak`, confirm.
4. Camera flashes, reboots (~1–3 min), no power interruption.
5. After reboot, log in. The displayed firmware version will still
   show the **stock build number** (e.g. 4867) because we don't modify
   `version.json`. That's correct — it means the camera will accept
   the next iteration's `_patched.pak` (build+1 in filename) as a
   newer update.

To verify the v2 patch worked:
```bash
curl -sI http://<camera>/downloadfile/Mp4Record/<YYYY-MM-DD>/<filename>.mp4
# Expect: HTTP 200, Content-Type: video/mp4
# If you get HTTP 404, the patch didn't take effect.
```

---

## 9. Performance results (Reolink Duo 3 PoE on 100 Mbps PoE switch)

### HTTP download throughput
Measured against a single 472 MB recording (5 min, main stream):

| Path | Time | Throughput | Notes |
|---|---|---|---|
| Stock `cmd=Download` HTTP CGI | — | 0 | Returns empty reply, broken handler |
| `/downloadfile/` direct (stock) | — | — | Returns 404, location is `internal` |
| Patched `/downloadfile/` direct | 44.3 s | **86 Mbps** | Saturates 100 Mbps PoE link |
| Baichuan port 9000 (existing) | 260.8 s | 14.5 Mbps | Real-time stream rate; needs remux |

Soccer-cam's `download_and_mux()` now probes HTTP first per camera, caches
the result, and falls back to Baichuan for cameras still on stock firmware.
Single-line change for callers — `http_port` defaults to 80.

### Encoded bitrate (16MP/h265, build 4879 = 20 Mbps cap)
Measured via ffprobe on real recordings:

| Test clip | Duration | Frames | avg fps | bitrate measured |
|---|---|---|---|---|
| Baseline (stock 4867, 12 Mbps cap) | — | — | 19.92 | up to ~12 Mbps (capped) |
| Patched 4879, mostly-static scene | 107.7 s | 2145 | 19.92 | **14.4 Mbps** |
| Patched 4879, busier scene | 92.9 s | 1851 | 19.92 | **16.15 Mbps** |
| Theoretical encoder ceiling | — | — | 19.92 | 20.5 Mbps (CBR test would confirm) |

VBR is the default — actual bitrate scales with scene complexity. Both
patched clips exceeded the stock 12 Mbps cap, confirming the patch works
end-to-end. Set `bit_ctrl=1` in SetEnc to force CBR if you need a constant
output rate.

### Frame rate
| Path | r_frame_rate | avg_frame_rate |
|---|---|---|
| Stock / bitrate+http patched | 20/1 | 19.92 fps |
| `movz w1,#0x14` patched to 30 (build 4908) | 50/3 | **16.67 fps** (worse) |
| `movz w1,#0x14` patched to **21** (build 4909) | **21/1** | 21 fps, 0 drops |

Asking for 30 makes throughput **worse** than asking for 20. This is *not*
sensor limiting — see section 15, which supersedes the earlier reading of this
table.

---

## 10. Recovery procedure if a future patch bricks something

What we have ready to go without UART:
1. **Web UI still loads but app daemons are broken** → re-flash stock
   `.pak` via the same upload UI. Tested working — the upload path
   doesn't depend on the app partition.
2. **Web UI dead but camera reachable on Baichuan port 9000** → use the
   Reolink Client desktop app's manual upgrade flow (it talks Baichuan).
3. **Camera unreachable but boots** → factory reset (long-press the
   reset pinhole 10 s while powered). Most Reolinks restore a known-good
   config.
4. **Camera doesn't boot at all** → UART required. Pinout for the Duo 3
   PoE is **not publicly documented**; expect 3 pads near the sensor at
   3.3 V / 115200 8N1. UART hookup procedure is in
   [`UART_HOOKUP.md`](#) (not yet written — would be the first thing
   if a brick ever happens).
5. **u-boot dead** → SOIC8 clip + CH341A external NOR flasher. Take a
   pre-modification SPI dump first if you ever go this route.

We did **not** modify `loader`, `fdt`, `atf`, `uboot`, `kernel`,
`rootfs`, or `ai` — only `app`. So the boot chain through u-boot and
kernel is byte-identical to stock, which keeps the secure-boot eFuse
question moot.

---

## 11. Things still unknown / future work

- Whether the secure-boot eFuse is blown. Empirically we've flashed many
  times without issue, but we'd only find out if u-boot itself was modified.
- The `cmd=Download` CGI bug (`response_type=0xad` not handled). Could be
  fixed in firmware by either (a) changing the byte to `0x52` ('R') in
  the dispatch table — but the Download handler may not populate the
  X-Accel-Redirect URL, so this needs more disassembly; (b) patching the
  response emitter's default case.
- **Frame-rate ceiling (INVESTIGATED, not achievable via flash)** —
  Sensor hardware is **OmniVision OS08C10** (found in
  `rootfs_extracted/lib/modules/5.10.168/hdal/sen_os08c10/nvt_sen_os08c10.ko`),
  which natively supports 4K@60fps. The Duo 3 uses TWO OS08C10's (master
  + slave, `sen_os08c10_slave`). So the 20 fps cap is **NOT a sensor
  limit**. Sensor driver has `sen_chg_fps_os08c10` which writes VTS
  registers 0x380E/0x380F/0x3840 — no hardcoded clamp.
  Router-side patches (v10, v17) successfully lift the API-level cap
  (dropdown shows 25/30) but the encoder silently clamps to 20 fps at
  16MP. No `cmp w_, #0x14` hardcoded cap exists in any app binary
  (cgi/router/device/recorder) NOR in kdrv_h26x.ko / kdrv_videocapture.ko.
  **RESOLVED 2026-08-15 — see section 15.** It is the first option: a
  throughput ceiling in the **capture front-end** (sensor readout + SIE/ISP for
  two 3840x2160 streams), not in the encoder. The requested capture rate is
  freely settable (patching `0x8bb1c` to 30 gives `VIDEOCAP frc = 30/1`), but
  `VIDEOCAP` then only *produces* ~17 fps and the pipeline delivers 16.67 fps —
  worse than leaving it at 20. Raising fps therefore requires reducing pixels
  per frame, not requesting more frames.
- **Sub-stream improvements** — patches focused on main stream. Sub stream
  bitrate range is `[256, 512, 1024, 1536, 2048]` (max 2 Mbps); separately
  capped, untouched.
- **Network-state-aware recording (Goal #3)** — orthogonal to firmware.
  Could be done off-camera via tiny Pi/script that watches reachability and
  POSTs `/api.cgi` to flip recording modes; or in-camera via a startup
  script in the rootfs partition (`netstate_init.sh` design).
- **Shutter-speed control (Goal #4) — RESOLVED via API, no patch needed.**
  `GetIsp` / `SetIsp` expose full ISP control including shutter and gain.
  See section 13 below for the API contract and soccer-tuning recipes.

---

## 13. Shutter / exposure control (no firmware patch required)

The ISP is controlled via the `GetIsp` / `SetIsp` plaintext JSON API.
No patched firmware needed — stock firmware already exposes the full
control surface. Verified on firmware 4867.

### API contract
```
GetIsp  action=0   -> current ISP state
GetIsp  action=1   -> state + range (= allowed values)
SetIsp  action=0   -> apply new ISP config
```

### Isp struct fields relevant to shutter / motion-blur
| field | current value | range | meaning |
|---|---|---|---|
| `exposure` | `"Auto"` | `["Auto", "LowNoise", "Anti-Smearing", "Manual"]` | AE priority mode |
| `shutter` | `{min:0, max:125}` | `{min:0, max:125}` | shutter table index (higher = faster) |
| `gain` | `{min:1, max:62}` | `{min:1, max:100}` | gain table index (higher = more amplification = brighter but noisier) |
| `antiFlicker` | `"Off"` | `["Other","50HZ","60HZ","Off"]` | powerline flicker compensation |
| `dayNight` | `"Color"` | `["Auto","Color","Black&White"]` | color mode |

**`exposure` modes explained** (standard OmniVision/Novatek ISP naming):
- `"Auto"` — AE balances shutter and gain for brightness (stock default).
- `"LowNoise"` — AE prefers lower gain, allows longer shutter. Best for
  static/low-light scenes; produces more motion blur.
- `"Anti-Smearing"` — AE prefers faster shutter, allows more gain.
  **This is the soccer-action mode** — minimizes motion blur at the
  cost of noise.
- `"Manual"` — user fixes both shutter and gain by setting
  `shutter.min == shutter.max` and `gain.min == gain.max` in the Isp
  struct. (The min/max notation is how the API takes scalars.)

### Soccer recipe (tested & working)
```bash
bash runtime/set_exposure.sh antismear
# -> exposure: Anti-Smearing (AE picks fastest sustainable shutter)
```

This was applied and confirmed via GetIsp round-trip. Actual shutter
speed impact best measured by recording action under known lighting
and comparing motion blur visually.

For full manual override:
```bash
bash runtime/set_exposure.sh manual 100 40
#                                 shutter gain
#         100 -> fast shutter (index)
#         40  -> moderate gain
```

### Persistence (CONFIRMED)
Isp settings are written to the camera's `para` partition and **persist
across reboots natively** — no cron, no patch, no startup script required.
Verified 2026-04-20 by setting `exposure: Anti-Smearing`, rebooting the
camera, and confirming `GetIsp` still reported Anti-Smearing.

Revert with `bash runtime/set_exposure.sh auto`.

### Effectiveness proof (A/B test, 2026-04-20)
Recorded ~60-77 second clips of the same cartoon fight scene under each
exposure mode. Findings:

| metric | Auto | Anti-Smearing | delta |
|---|---|---|---|
| bitrate | 14.51 Mbps | 14.80 Mbps | +2.0% |
| avg P-frame | 80.3 KB | 81.4 KB | +1.4% |
| max P-frame | 263 KB | 282 KB | **+7.0%** |
| peak Laplacian variance (edge sharpness) | 113 | **217** | **+92%** |

The peak edge-sharpness difference is the dispositive result:
Anti-Smearing captures ~2x the high-frequency edge detail during
static-but-detailed frames. A visible motion-blur ghost (double
silhouette of a moving character) is present in the Auto-mode busy
frame; the Anti-Smearing busy frame at similar scene complexity shows
no such artifact.

Scripts that produced this analysis:
- `runtime/set_exposure.sh <mode>` - switch modes
- `verify/fetch_and_analyze.sh <tag>` - download + ffprobe the most recent recording

### What about daytime vs. nighttime?
The Duo 3 auto-switches between `dayNight: Color` and `Black&White` via
the `dayNightThreshold` (currently 50 / 100). Manual exposure mode
applies to BOTH modes — be aware that a shutter index tuned for
daytime may be too dark at night. Consider leaving `exposure: Auto`
for overnight recordings and switching to `Anti-Smearing` for
scheduled game windows via a cron / scheduled API call.

---

## 14. Sensor details

Found via `rootfs_extracted/lib/modules/5.10.168/hdal/sen_os08c10/nvt_sen_os08c10.ko`:

- **Sensor**: OmniVision OS08C10 (8 MP 1/1.8" CMOS)
- **Config**: dual-sensor — master `sen_os08c10` + slave `sen_os08c10_slave`
- **Native capability**: 4K (3840×2160) at up to 60 fps
- **Stitched output**: 7680×2160 (= 16MP, side-by-side composite)
- **Mode-switch function**: `sen_chg_mode_os08c10` (1124 bytes)
- **FPS-change function**: `sen_chg_fps_os08c10` (288 bytes, writes VTS
  registers 0x380E/0x380F/0x3840)
- **Mode table**: `os08c10_mode_1` — 10496-byte register-write sequence
  for the sensor's single supported mode in this firmware

The 20 fps behaviour at 16MP comes from:
1. **`device`'s hardcoded rate**: `movz w1, #0x14` in `Na_video_encoder_build_basic`
   (`FUN_0048b630`, file offset `0x8bb1c`). **This sets the capture (VI) frame
   rate, not merely an encoder cap** — see section 15.
2. **UI dropdown cap**: `router` `FUN_00465584` at file offset `0x6565c` —
   patched to 25. Lets the web UI offer 25 fps at 7680×2160.
3. **A real ceiling of roughly 330 Mpix/s, in the capture front-end.** The
   number is right; the earlier attribution to the *encoder ASIC* is not
   supported by direct measurement. Section 15 shows `VIDEOCAP` itself
   producing only ~17 fps when asked for 30, so the encoder never had the
   frames to drop.

---

## 15. Where the 20 fps ceiling actually is (measured on-camera, 2026-08-15)

Earlier sections concluded "sensor-limited at 20 fps" and "encoder ASIC drops
~20% of frames". Both were inferred from the *outside* — nobody had a shell, so
the only observable was the fps of the resulting recording. With on-camera
access to `/proc/hdal/{vcap,vprc,venc}/info` the picture is different.

### The capture rate is not sensor-locked

`movz w1, #0x14` at `device` file offset `0x8bb1c` is **the capture frame rate**,
not a clamp on a value sourced from config. Patched to 30 (build 4908):

```
VIDEOCAP 0 IN:  3840x2160 RAW12  frc = 30/1     (was 20/1)
```

The sensor and VI reconfigured to 30 fps without complaint, which disproves
"sensor-limited". It is also unconditional: `/mnt/para/0_0_enc.cfg`'s
`framerate="20"` was ignored while the patch was in place — capture stayed at
30/1 until the firmware was reverted. `0_0_enc.cfg`'s `framerate` drives encoder
rate control, not capture.

### But the pipeline cannot sustain 30 at 16MP

Actual recording, 7680×2160 H.265, `ffprobe -count_frames`:

```
nb_read_frames = 1442      duration = 86.513 s      ->  16.67 fps
r_frame_rate   = 50/3      avg_frame_rate = 721000/43269
```

**Requesting 30 yields 16.67 fps — worse than the 19.92 fps you get by
requesting 20.** Over-committing degrades total throughput rather than
saturating it, which is the signature of buffer/bandwidth contention, not of a
hard rate limiter.

Achieved pixel rates: 19.92 fps × 16.6 Mpix = **330 Mpix/s** at the 20 fps
setting, versus 277 Mpix/s at the 30 fps setting. The ~330 Mpix/s ceiling in
section 14 is real; asking for more than it can deliver costs ~16%.

### The front-end never produced 30 fps

The counters in `/proc/hdal/*/info` are **rolling per-second rates**, not
cumulative totals (two samples 10 s apart read identically). Read that way, at
the 30 setting:

| stage | rate |
|---|---|
| `VIDEOCAP 0` OUT NEW/PROC/PUSH | **17 /s** |
| `VIDEOPROC 2` (VSP stitcher) IN PUSH | 33 /s (= both sensors) |
| `VIDEOENC 0` IN frc | **16/16** |

Capture only ever produced ~17 fps; everything downstream simply follows it.
For contrast, at the stock 20 setting `VIDEOCAP 0 OUT NEW` reads exactly `20`.

So the limit is in the **capture front-end** — sensor readout plus SIE/ISP for
two 3840x2160 streams — not in the stitcher, the encoder, or the userspace
hand-off.

> **Do not use `VIDEOPROC 2 USER WORK STATUS` drops as evidence of a
> bottleneck.** That counter reflects whether a userspace consumer is pulling
> the stitched main stream. With recording disabled it reads e.g.
> `PULL 35, drop 34` on a perfectly healthy camera running 20 fps, because
> nothing is consuming out[0].

CPU is not the constraint either: 57-77% idle across both cores, `device` at
0-7%, with `ctl_sie_isp_tsk` / `ctl_ipp_buf_tsk` sitting in `D` state waiting on
hardware. Adding consumer threads to a producer-limited pipeline cannot help.

### Exposure was ruled out

The first 16.67 fps reading was suspicious because it is exactly 60.0 ms/frame,
which looks like an exposure limit. It is not:

- `exposure: Manual`, `shutter {min:100,max:100}`, `gain {min:62,max:62}` → 16/16
- `exposure: Auto` in a well-lit room → still 16/16

Delivered rate did not move, so frame time is not being set by integration time.

### The API's 20 fps cap is separate, and is pure policy

`GetEnc action=1` offers `frameRate: [20,18,16,15,12,10,8,6,4]` for the main
stream **and** `[20,15,10,7,4]` for the 1536×432 sub-stream. A 0.66 Mpix H.264
stream is nowhere near any throughput limit, so that list is a policy table, not
a measurement. Do not read the API's 20 as evidence of a hardware ceiling.

### What this means for raising fps

Raising `movz w1,#0x14` alone makes things *worse*. Because the ceiling behaves
like ~330 Mpix/s of pipeline throughput, buying frame rate requires **reducing
pixels per frame**, not just asking for more frames. Untested candidates, in
increasing order of effort:

- **Crop the stitched output** (`HD_VIDEOPROC_PARAM_OUT_CROP` on `VIDEOPROC 2`
  out[0], currently `OFF:{0,0,0,0}`). Exposed as `GetCrop`/`SetCrop` in
  `cgiserver.cgi` but gated behind the `videoClip` ability, which this model
  reports as `{"permit":0,"ver":0}`.
- **Windowed sensor readout** — fewer rows via `sen_chg_fps_os08c10`
  (VTS registers `0x380E/0x380F/0x3840`). The OS08C10 does 4K60 natively. This
  changes source geometry, so the stitch calibration must move with it.

Only the second can help. Because the constraint is in the **capture
front-end**, cropping the *stitched output* reduces work downstream of the
bottleneck and will not buy frame rate — it is worth doing for bit allocation,
but not for fps. Reducing rows read out of the sensor attacks the actual
constraint.

Neither has been tested.

### The sensor timing model (and how to get 21 fps)

Parsed from `os08c10_mode_1` in `nvt_sen_os08c10.ko` (`.data+0xdd0`, 656 entries
of `{u32 addr, u32 len, u32 val, u32 pad}`):

| register | value | meaning |
|---|---|---|
| `0x3800..0x3807` | x 0..3871, y 0..2191 | readout window (3872 x 2192) |
| `0x3808/0x3809` | 3840 | output width |
| `0x380a/0x380b` | 2162 | output height |
| `0x380c/0x380d` | **2592** | HTS |
| `0x380e/0x380f` | **2314** | VTS |
| `0x3814/0x3815` | 0x11 / 0x11 | no binning, no skipping |

```
fps = PCLK / (HTS * VTS)
```

The measured 20.00 fps implies **PCLK = 20 x 2592 x 2314 = 119.96 MHz**, i.e.
exactly 120 MHz. `sen_chg_fps_os08c10` derives VTS from the requested rate, so
the requested fps is what ultimately sets VTS.

VTS cannot fall below the readout height (~2170 for 2162 rows), so at full
height the hard ceiling is:

```
120e6 / (2592 * 2170) = 21.33 fps
```

**This is why 30 was never reachable — it is arithmetically impossible at full
height, not a software clamp.** 21 fps *is* reachable, and works end to end:
patch `device+0x8bb1c` to `movz w1, #21`, giving `VIDEOCAP` a steady 21/s with
zero drops and `VIDEOENC IN` at 21/21. Verified with a real recording
(7680x2160 HEVC, `r_frame_rate = 21/1`).

Caveat: AE will hold the delivered rate lower whenever exposure exceeds the
frame period — a 1/20 s exposure pins output at 20 fps regardless. Full daylight
is needed to actually see 21.

### Going past 21 requires fewer rows — and the ISP blocks it

Since `HTS` and `PCLK` are fixed, the only lever is VTS, and VTS is floored by
the readout height. Windowing the sensor therefore raises the ceiling:

| window rows | VTS floor | max fps |
|---|---|---|
| 2160 | 2168 | **21.3** |
| 1440 | 1448 | 32.0 |
| 1080 | 1088 | 42.5 |
| 720 | 728 | 63.6 |

Patching both `nvt_sen_os08c10.ko` and `nvt_sen_os08c10_slave.ko` to a
3840x720 window (`0x3802/0x3803` = 720, `0x3806/0x3807` = 1471,
`0x380a/0x380b` = 722, `0x380e/0x380f` = 772) **does reconfigure the sensors** —
`VIDEOCAP` produced 25 fps. But no usable video comes out, because the ISP is
still set up for the old geometry:

```
ERR: ctl_ipp_int_ime_path_adj() p0 scl_size (3840, 2160) != in_size (3840, 720)
ERR: ctl_ipp_process_raw() vdoprc0 ime adj fail
```

Every frame is rejected at the IME path adjust for both `vdoprc0` and
`vdoprc1`; `Snap` times out because no frame is ever produced. The sensor mode's
advertised dimensions in `mode_basic_param` (`.data+0x30` = 2162,
`.data+0x40` = 2160) were patched too and were **not** enough — `device`
configures the videoproc scaler from its own resolution table, not from what the
sensor driver advertises.

**`mode_basic_param` carries three size pairs, not one.** The first attempt
patched only two and the sensor stayed slow. The full set, per driver:

| offset | stock | meaning |
|---|---|---|
| `+0x02c` / `+0x030` | 3840 / 2162 | readout size |
| `+0x03c` / `+0x040` | 3840 / 2160 | output size |
| `+0x074` / `+0x078` | 3840 / 2160 | **third pair — easily missed** |
| `+0x080` | 2592 | HTS |
| `+0x088` | 2314 | VTS |

Patching **all three pairs plus VTS** in both `nvt_sen_os08c10.ko` and
`nvt_sen_os08c10_slave.ko` took `VIDEOCAP` from 25 to **50 fps produced**. So
the sensor side is fully solvable.

### What still blocks it: `device` fixes the stream geometry

Even with the sensors at 720 rows and 50 fps, `VIDEOPROC` and `VIDEOENC` stay at
3840x2160 / 7680x2160 and the ISP keeps rejecting frames. `device` decides the
stream geometry independently of what the sensor driver advertises, and the IME
`p0` path requires `scl_size == in_size`, so a 720-row input against a
2160-row requested output can never bind.

Ruled out as the source of that geometry:

- **The `size` code in `/mnt/para/0_0_enc.cfg` is ignored for the main stream.**
  Changing it from `78` (7680x2160) to `81` (2560x720) and rebooting left the
  stream at 7680x2160 with zero effect — same as `framerate`, this model has it
  fixed.
- `device` holds no `(3840,2160)` or `(7680,2160)` constant pair, u16 or u32, so
  the dimensions are computed rather than tabulated.
- The `"OS08C10"` / `"IMX415"` strings have **no** pointer references, so there
  is no sensor-profile table keyed by name — they are inline comparisons.

Two further candidates were found, patched, flashed and **falsified**. Both
looked correct statically; neither changed the runtime geometry. Record them so
nobody burns the cycles again:

1. **The u16 resolution arrays.** Solved exactly — three known code→resolution
   mappings (70→1536x432, 78→7680x2160, 81→2560x720) give a unique base for
   each array: `width[]` at file `0x3240ae`, `height[]` at `0x32416a`, indexed
   by size code, so `height[78]` is at file `0x324206`. Patching it 2160→720
   had **no effect**. These arrays feed reporting/validation only.
2. **`Na_sensor_get_resolution` (`FUN_0048a420`).** A switch on
   `*(param_1 + 0x2814)` writing width→`*param_2`, height→`*param_3`, called by
   `Na_video_encoder_start`. Case `0x4e` (=78) holds
   `movz w3,#7680` @ `0x8a7f4` and `movz w3,#2160` @ `0x8a7fc`. Patching that
   height had no effect; patching **all four** `movz w3,#2160` sites in the
   function (`0x8a768`, `0x8a7fc`, `0x8a86c`, `0x8ab64`) also had **no effect** —
   the stream stayed 7680x2160 with the ISP still erroring. So this function is
   not on the runtime configuration path either, or the live resolution index is
   none of those cases.

One useful positive from that work: `*(param_1 + 0x2884)`, the runtime fps
clamp, has exactly **one writer** — `movz w1,#0x14` / `str w1,[x19,#10372]` at
file `0x8bb1c`/`0x8bb20`. It is the same constant the fps patch already changes,
so no second cap needs lifting.

**Recommendation: stop hunting constants.** Four independently-plausible
candidates have now been patched with zero runtime effect, which means the
geometry reaches the drivers by a path static analysis has not revealed.
`device` is dynamically linked, so the direct way to see it is to `LD_PRELOAD`
an `ioctl()` logger and record the actual bring-up sequence — every
`(fd, cmd, struct)` the ISF layer receives. That both identifies the exact call
carrying 2160 and doubles as the specification for replacing `device` outright.

**Done, 2026-08-15/16 — see `ISF_PARAM_MAP.md`.** The `LD_PRELOAD` capture was
taken (two traces, 231 k and 440 k ioctls) and the Novatek ISF protocol behind
`/dev/isf_flow0` decoded from the shipped `.ko` files. The call carrying 2160 is
`ioctl(0xc0204905, {path_id = 0x00910000, param_id = 0x00001011, ptr, len = 16})` —
VideoProc 0 out[0] `VDO_SIZE`, payload `{dir, pxlfmt, width, height}` — plus its
twin on `0x00920000`; the 7680×2160 main stream is the same param on
`0x00930000` (VideoProc 2 out[0]) and `0x01110080` (VideoEnc in[0]). That param
is handled entirely inside `kflow_common.ko`, which is why searching
`kflow_videoprocess.ko` for geometry handling found nothing. **The payload
itself is still unknown** — it travels behind a userspace pointer and the
tracer logged only the 32-byte ioctl struct, so no dimension appears anywhere in
either trace. `ISF_PARAM_MAP.md` §7 lists the single-command captures needed on
the next camera visit, `cat /proc/hdal/flow` first.

**Practical consequence: on this firmware 21 fps is the hard ceiling**, because
the sensor must produce 2160 rows for the ISP to bind, and 2160 rows caps VTS at
~21.3 fps. Unlocking the windowed modes needs `device`'s stream geometry
cracked first; the sensor work is already done and reversible.

### Reproducing

```bash
# on-camera (needs a shell; stock firmware has none -- see section 5d)
grep -A2 "VIDEOCAP 0  IN FRAME"        /proc/hdal/vcap/info   # requested rate
grep -A2 "VIDEOCAP 0  OUT WORK STATUS" /proc/hdal/vcap/info   # ACTUAL produced /s
grep -A3 "VIDEOENC 0  IN FRAME"        /proc/hdal/venc/info   # delivered to encoder
top -b -n 1 | head -5                                          # confirm CPU is idle
# off-camera, against a fetched recording
ffprobe -v error -select_streams v:0 -count_frames \
        -show_entries stream=nb_read_frames,duration,r_frame_rate -of default=nw=1 rec.mp4
```

---

## 15b. The two sensors are perfectly synchronised; the ISP is the wall (measured 2026-08-16)

Section 15 located the ceiling in "the capture front-end — sensor readout plus
SIE/ISP". Live per-engine counters split that pair apart: **capture is clean and
the ISP is saturated.** A working hypothesis that "~45 of 50 frames survive
dual-sensor pairing" is wrong in mechanism — the frame loss is real and the
arithmetic is close, but nothing is failing to pair.

Measured at steady state, geometry stamped `7680x2160 @ 25/25` at `VIDEOENC 0
IN`, uptime 400-1300 s (all samples outside the boot window).

### The sensors do not drift, and capture loses nothing

`/proc/kflow_sie/info` accu counters are **cumulative** (unlike `/proc/hdal/*/info`,
which self-reset on read — see the warning in section 15). Over a 60.04 s window:

| | sensor 0 (ISP 0) | sensor 2 (ISP 2) |
|---|---|---|
| VD interrupts | **1500** | **1500** |
| `new_ok` | 1500 | 1500 |
| `new_fail` / `drop` / `in_q_ful` / `out_q_ful` | 0 | 0 |

24.983 fps each, deltas *identical* every window, and the two VD counters keep a
**constant offset of 7** (a start-time artefact: `ctl_sen` shows sensor 2's
`chgmod` 304 ms after sensor 0's) with **zero drift over 1500 frames**. Both
`VIDEOCAP 0` and `VIDEOCAP 2` OUT read `NEW 25 / PROC 25 / PUSH 25`, all drops
and errors zero.

They cannot drift, because they are the same clock. `/proc/kflow_sen/info`
reports for **both** chips `tge_vdhd 0x00000001`, `tge_vd_evt 0x00000001`,
`signal_type SLV`, and byte-identical `tge_signal(hd_sync 8, hd_period 415,
vd_sync 2313, vd_period 2314)`. Separate mclk sources (`MCLK` / `MCLK2`) only
clock the sensor chips themselves; VD comes from the TGE to two slaves.

The TGE has four VD/HD generators (`tge_setVdHd` / `Vd2Hd2` / `Vd3Hd3` /
`Vd4Hd4`, register stride 0x1C from 0x28), all enabled by one store to bits
16-19 of reg 0x00 and reloaded by one global LOAD strobe (`tge_setLoad` writes
`0xf06`), so any two channels are frequency-locked regardless. TGE "phase"
(reg 0x08) is **rising/falling edge only** — `kdrv_tge_set_vdhd_param` rejects
anything but 0/1 with `"Unknown vd_phase %u"` — so there is no phase-offset
register to trim even if one were wanted.

Static analysis of `ctl_sen_tge_open` suggested cap 0 and cap 2 sit on
*different* channels (ch1/MCLK1 and ch2/MCLK2, selected by the `sensorsync`
pinmux — FDT `/top@2,f0010000/sensorsync/pinmux = <0x84218421>`, the only
non-zero sensor pinmux group). **The live reading disagrees and wins:** the
channel bitmask reads `0x1` for both. Either way the measured result is the
same and is what matters — 1500 VDs each in 60.04 s with zero drift. Resolving
one-channel-vs-two would need `echo dumpinfo > /proc/kdrv_tge/cmd && dmesg`
(the dump prints per-channel VD Period / HD period / Clock source to printk,
not to the proc file), which is a write and was not done.

Two corroborating negatives from the driver source: `_isf_vdocap_do_setportstruct`
**refuses** any software sync while the TGE is on —
`"ERR:%s() Only support HW tge sync by pinmux"` when `vcap_sync_set != 0` — and
the SIE's own re-alignment loop (`ctl_sie_vd_sync_isr_proc`, which stretches one
frame by an `adj_t` to walk two sensors together) is reachable only via
`ctl_sie_set_sync_info` mode 2, which the live dump shows is mode 0. There is no
FSIN/XVS pin: a scan of the whole rootfs and app for
`FSIN|XVS|XHS|sensor_sync|vsync_out` returns nothing, and
`sen_os08c10_539.cfg`'s only GPIOs are the two **resets**
(`id_0_rst_pin 0x46` = `S_GPIO_6`, `id_2_rst_pin 0x47` = `S_GPIO_7`).

Two corroborating negatives: the SIE's own cross-sensor alignment block
(`/proc/kflow_sie/info` `-----sync info-----`: `mode, sync_id, sync_diff,
adj_thres, adj_auto, …`) is **all zeros — disabled**, and the SIE group/combine
feature is unused (`-----group info-----`: each sensor its own group, `comb_num
1`), so the SIE is not the stitcher either.

The sensor has exactly one mode (`max_senmode 1`, `MODE_1`, 3840x2160 @ 25.00,
`fpsxbase dft/max/chgmode/cur = 2500`). **Reduced output geometries are produced
by downscaling downstream, so the capture layer is bit-identical at 4096x1152 and
7680x2160** — a sync cap cannot appear at one geometry and not the other.

### `isp_dev_get_sync_item` is 3A/IQ metadata, not frame pairing

`nvt_isp.ko`, `.text+0x8d84` (Ghidra `00108dc4`). It is a **24-slot ring of
per-frame ISP parameters** (0x54 bytes/slot, per ISP id), written by
`isp_dev_set_sync_item` and read back by the 3A/IQ threads. `param_2` selects the
pipeline stage whose frame counter to index by — 0 `isp_sync_id_sie`,
1 `isp_sync_id_ipp`, 2 `isp_sync_id_enc`; `param_3` selects the item
(`AE_STATUS`, `TOTAL_GAIN`, `DGAIN`, `LV`, `EV_RATIO`, `CGAIN`, `CT`,
`HBS_PARAM`, the `ca`/`la`/`va` ROIs …).

The mismatch test at `001096xx` is `(cur_framecnt - slot_framecnt) < 0x18`. It
means *"the metadata for the frame I am asking about is ≥24 frames stale"* and
returns `-5`; the caller simply goes without that parameter. Callers, from
`.rela.text`: `ae_flow_auto_process`, `awb_flow_process` (3 sites) and
**`iq_flow_process` (50 sites)**. Nothing pairs sensors anywhere in it.

So a `sync info not match` flood is a **symptom of the 3A/IQ threads running
late**, and it over-reports badly: one late IQ pass emits up to 50 lines.

It is also gated harder than it looks. From the disassembly at `00109698`:

```
0010969c  and w20,w0,#0x20000000       ; dbg_mode & WRN bit
001096a0  tbz w0,#0x1d,0x001096b4      ; bit clear -> skip the unlimited printk
001096b0  b.hi 0x00109774              ; isp_debug_level > 1 -> PRINTK (no rate limit)
001096c0  bl  isp_dbg_check_wrn_msg    ; returns (arg == 0 && counter < 20)
001096c4  cbz w0,0x001096e0            ; -> return -5 silently
```

`isp_debug_level` is `.data+0x11f8` = **3** (file offset `0x14620` in
`nvt_isp.ko`), so the level gate passes. `dbg_mode[]` is `.bss` (`0x11b2f8`,
block `.bss` 0x11ac40-0x11b933) = **0 at load**, so the *unlimited* printk is off
and the surviving path is capped by `isp_dbg_check_wrn_msg` at **20 lines for the
module's lifetime** (counter `.bss` `0x11b320`, threshold `0x14`;
`isp_dbg_clr_wrn_msg` has no caller in any hdal module).

**A sustained flood therefore requires something to have set `dbg_mode` bit 29
(0x20000000) for that ISP id** — after which every mismatch prints, unlimited, to
`console=ttyS0,115200` (`/proc/cmdline`; `/proc/sys/kernel/printk` = `7 4 1 7`,
so plain `printk()` at level 4 reaches the UART; `printk.time = N`). At ~65 chars
that is ~5.6 ms of blocking UART per line, ~280 ms per late IQ pass. If a flood
was genuinely observed, it was self-amplifying and worth killing on its own — but
it is a consequence of the ISP being late, not a cause of frames failing to pair.

### The real pairing mechanism: a userspace timestamp match, +/-30000 ticks

Pairing is not in the kernel at all. `device` runs a thread literally named
**`bc_stitch_main`** — confirmed live: `/proc/751/task/*/comm` lists it on the
running camera. It pulls one frame from `VIDEOPROC 0` out0 and one from
`VIDEOPROC 1` out0 (200 ms timeout each), compares `HD_VIDEO_FRAME+0x28`
(timestamp), and pushes both into `VIDEOPROC 2` in[0] as a 2-frame group.

The tolerance is a hardcoded immediate at `device` **file offset `0x81974`**,
verified by decoding the instruction word rather than trusting a decompiler:

```
0x81974: d2 8e a6 02  ->  sf=1 opc=2 fixed=0x25 hw=0 imm16=0x7530 Rd=x2
                      ->  MOVZ x2, #30000
```

followed by `subs`/`cneg`/`cmp`/`b.le` — i.e. `if (|tsA - tsB| <= 30000) push`.
Out of tolerance it increments a streak counter, logs `stitch thread frame %u
timestamp don't match`, and **still pushes the pair**; only on the 3rd
consecutive miss does it log `drop main %u.%s frame to sync` and
release+re-pull on whichever side is ahead. (All three format strings are
present in `device` at `0x3345d8`, `0x334620`, `0x3345b0`.) The kernel side
(`_isf_vdoprc_iport_do_push`) pairs only on an ordered index nibble and an
exact-equality "count" field — no window, no timeout, no wait.

**This tolerance is not the limiter, and widening it would not help.** The
missing frames are lost *before* pairing: `VIDEOPROC 1 IN drop` is a kernel
counter at the VideoProc **input**, upstream of anything the stitch thread can
see. A frame that is refused there never reaches an out-queue and never gets a
timestamp compared. The tolerance's only visible effect is secondary — it is
what discards the fast side's surplus, which is why `VIDEOPROC 0 USER PULL`
reads 26/s against `VIDEOPROC 1 USER PULL` 22/s: ~4 extra pulls per second are
the resync path re-pulling the left side.

Widening `0x7530` would therefore buy nothing and would cost picture quality —
it would push temporally-offset halves through the stitcher, tearing the seam
on anything moving.

### Where the frames actually go: one shared IPP at 99%

`/proc/kdrv_ipp/utilization` reads **`usage 99, fps 66`**, steady across every
sample. `/proc/kflow_ipp/info` shows three VideoProc clients on that one engine.
Measured `ctl_end` deltas over 60.64 s:

| IPP client | frames/s | what it is |
|---|---|---|
| `vdoprc0` | **25.00** | ISP pipe for sensor 0 (`VIDEOPROC 0`, `RAWALL`) |
| `vdoprc1` | **21.73** | ISP pipe for sensor 2 (`VIDEOPROC 1`, `RAWALL`) |
| `vdoprc3` | **19.97** | sub/ext stream splitter (`VIDEOPROC 3`, `YUVALL`) |
| **total** | **66.71** | matches the engine's own `fps 66` at `usage 99` |

The deficit is **entirely one-sided**, and it is not the sensor — it is the pipe
behind it. Five independent 1 s windows of `/proc/hdal/vprc/info`:

| | `VIDEOPROC 0` IN | `VIDEOPROC 1` IN |
|---|---|---|
| PUSH | 25 25 25 25 25 | 25 25 25 25 25 |
| **drop** | **0 0 0 0 0** | **3 3 4 4 3** |
| PROC | 25 25 26 24 25 | 21 22 21 21 22 |

Both sensors push a full 25 into their VideoProc; pipe 0 drops none, pipe 1 drops
3-4 every second. Cumulative since stream start the ratio is stable at
26296/30228 = **0.870**, so this is persistent, not jitter. `ctl_drop` is 0 for
both — frames are refused at the VideoProc *input* (out depth 1) because the pipe
is still busy, not discarded inside the ISP.

Everything downstream just follows the weaker arm: `VIDEOPROC 2` (the VSP
stitcher) emits `OUT0 NEW 21`, and `VIDEOENC 0 IN 0` reads `PUSH 20, drop 0`.

```
sensor 0 --25.0--> SIE 0 --25.0--> VIDEOPROC 0 --25.0--\
                                                        >-- VSP --21--> VENC --20-->
sensor 2 --25.0--> SIE 2 --25.0--> VIDEOPROC 1 --21.7--/
                                        ^ 99%-busy shared IPP starves this one
```

25.00 + 21.73 = **46.7 of 50** sensor frames reach the ISP. That is the "45 of
50" — the count was right, the mechanism was not.

> **INFERENCE (not proven):** the deficit lands wholly on `vdoprc1` because the
> three clients are serviced in a fixed order each VD and pipe 1 is behind pipe 0.
> The ordering itself was not observed; only that the loss is persistent and
> one-sided.

### What this means

There is nothing to fix in sensor synchronisation — it is exact. Widening a
pairing tolerance, deepening a pairing queue or reprogramming the TGE cannot buy
frames that are already arriving. Deeper input queues on `VIDEOPROC 1` cannot
help either: with the engine at 99% the shortfall is sustained throughput, so a
longer queue only adds latency before dropping the same frames.

The only lever is **less IPP work per second**, from one of:

- fewer IPP clients — `vdoprc3` alone accounts for 19.97 of the 66.71 jobs/s;
- fewer pixels per frame — windowed sensor readout, as section 15 already
  identified (right remedy, wrong reason: it helps because it cuts ISP load, not
  because the sensor is slow);
- fewer per-frame ISP functions — both raw pipes run `func_en 0x000002ad` with
  `WDR`, `DEFOG`, `3DNR`, `3DNR_STA`, `PRIMASK`, `YUV_SUBOUT` enabled
  (`/proc/kflow_ipp/info`, `---- ctrl handle func_en ----`). The bit-to-flag
  mapping is **not** sequential and has not been decoded — do not guess it.

### Next experiment (not yet run)

Shed the `vdoprc3` IPP load and re-measure. Via ISF that is param `0x1013`
(`VDO_FRAMERATE`, 4 bytes, packed `(num<<16)|den`) on the out-ports of unit
`0x0094` = `VIDEOPROC 3`; via the product API it is simply disabling the sub and
ext streams. Predicted: `vdoprc3` -> ~0 jobs/s, IPP `usage` off 99,
`VIDEOPROC 1 IN drop` -> 0, `VIDEOPROC 2 OUT0 NEW` -> 25, `VIDEOENC 0 IN 0
PUSH` -> 25. Refuted if `VIDEOPROC 1 IN drop` stays >= 3/s — most informatively
if IPP `usage` *does* fall and pipe 1 still drops, which would mean IPP
saturation is not the cause and DDR bandwidth or per-VD scheduling is.

---

## 16. Encoder ROI / per-region QP bias (STATIC ANALYSIS ONLY — see `ENCODER_ROI_QP.md`)

Half the encoded bits go to the treeline and the foreground spectators; the ball
and the players are starved. The encoder has ten ROI windows with per-window QP
offsets, and **nothing in the stock userspace ever sets them** — `device`'s
`hd_videoenc_set` (`FUN_005cd150`) has a working `case 0xc` (`OUT_ROI`) arm but
no call site anywhere passes 0xc, and `netserver` / `cgiserver.cgi` / `router`
contain no ROI string at all. So there is no config path to reuse.

The reachable lever is the kernel module's own debug command,
`echo vdoenc setroi <PathId> <RoiIndex> <Enable> <QP> <QPMode> <X> <Y> <W> <H>
> /proc/hdal/venc/cmd`, which reaches `NMR_VdoEnc_SetROI` directly and bypasses
`device` and HDAL entirely. That command is **broken on stock firmware**: its
nine `%d` conversions write 4-byte ints into a struct whose `qp`/`qp_mode` are
1 byte each, so the final `Height` write always zeroes them and the window
requests no bit reallocation. `builds/build_roi_qp.sh` fixes it with a 26-byte,
same-length format-string replacement inside `kflow_videoenc.ko`, and installs
`S37_RoiQp`, which applies a per-game window from `/mnt/sda/soccercam/roi.conf`.

**None of this has run on hardware** — the camera was bricked and offline
throughout. `ENCODER_ROI_QP.md` carries the full evidence (structs, offsets,
decompiled call sites), the route comparison, the open questions (coordinate
units are *not* established), and the prove-out sequence including its negative
controls.

---

## 12. References / prior art

- [vmallet/pakler](https://github.com/vmallet/pakler) — base PAK unpacker.
  Has wrong CRC algorithm and section shift for this firmware.
- [gabest11/reolink_firmware_patcher](https://github.com/gabest11/reolink_firmware_patcher) —
  documented the "nginx config is in the device binary" trick. The
  `internal; → autoindex on;` patch idea came from his README.
- [AT0myks/reolink-fw](https://github.com/AT0myks/reolink-fw) and
  [AT0myks/reolink-fw-archive](https://github.com/AT0myks/reolink-fw-archive) —
  higher-level firmware tooling and a tracker of historical pak versions.
- [CVE-2025-60855](https://cybermaya.in/posts/Post-45/) — Reolink Doorbell
  Wi-Fi accepts unsigned repacked firmware; sibling-model evidence that
  the Duo 3 PoE's signature check is similarly cosmetic.
- [thirtythreeforty/neolink](https://github.com/thirtythreeforty/neolink) —
  Baichuan protocol reverse engineering reference.
- [OpenIPC NT9856x branch](https://github.com/OpenIPC/linux/tree/novatek-nt9856x) —
  community work on this SoC family; Duo 3 PoE not yet supported.

---

*Document covers work performed 2026-04-19 against firmware
`IPC_NT15NA416MP.4867_2505072124`. If Reolink ships a new firmware
version, re-run the v2 builder against the new stock pak — it will fail
loudly (assertion mismatch) if the config text changed, rather than
silently producing a bad pak.*
