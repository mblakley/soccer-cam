# Reolink Duo 3 PoE — build log / artifact tracker

Firmware `.pak` files are **not** committed (see `.gitignore`). They live under
`~/Downloads/Reolink_Duo_3_PoE_2505072124/`. This file tracks what each built
artifact contains, its sha256, and where it is, so we always know what to flash
or recover to.

> ⚠️ **The camera validates the `.pak` FILENAME.** Local Upgrade rejects any name not
> matching `IPC_NT15NA416MP.<build>_2505072124.Reolink-Duo-3-PoE.16MP.REOLINK*.pak`
> with **"Failed to recognize the file format"** — regardless of valid CRC/contents.
> The short `soccercam_*.pak` names under `…/BUILT/` are **byte-identical** to the
> correctly-named copies in the parent dir but **will NOT flash**. Always flash the
> `IPC_NT15NA416MP.…REOLINK…` name. (Confirmed on-camera 2026-06-29: same sha256, only
> the name differed — `soccercam_SIMPLE_fixes_4897.pak` rejected,
> `IPC_…4897…_soccercam_v2.pak` accepted.)

## Recovery artifacts (`…/RECOVERY/`)
| File | sha256 | What |
|---|---|---|
| `FACTORY_STOCK_4867.pak` | `1668c9df…` | Untouched stock Reolink firmware — factory recovery, always works. |
| `CURRENT_WORKING_netstate_4896.pak` | `678c1224…` | Reproduces the camera's pre-2026-06-29 live config (v1 netstate daemon + home router MAC [redacted — see netstate README on MAC discovery] + HTTP `/downloadfile/` unlock + 20480 bitrate). Flash to restore "what we had". |

## "Simple fixes" firmware — BUILT, ready to flash (`…/BUILT/`)
| File | sha256 |
|---|---|
| `soccercam_SIMPLE_fixes_4897.pak` (= `IPC_NT15NA416MP.4897_…_soccercam_v2.pak`) | `da14af6e…` |

Contents (layered on stock 4867):
- HTTP `/downloadfile/` unlock (carried)
- Main-stream bitrate cap 20480 kbps (carried)
- **`S99_NetState` v2** — home/away recording **+ home power-on stub cleanup** (deletes the boot-window stub created at home, only files newer than this boot)
- **Free-space reserve 500 MiB → 20 GiB** — one-instruction patch in `libStorageFileManager.so` `Get_storage_space` (`d2a3e800`→`a000c0d2` @ file off `0x44788`). Fixes mid-game **truncation**: the overwrite now keeps 20 GB free so the 8K main stream's 780 MB segment writes never fail.

Build: `builds/build_soccercam_v2.sh` (driven by `/tmp` wrapper that carries creds/MAC from 4896).

## The full custom build — 4932 CURRENT ON THE CAMERA (flashed 2026-11-30)

Build: one command, `builds/build_soccercam.sh` (arguments as in
`docs/PATCHING_GUIDE.md`, Step 4). From 2026-11-29 it runs the encoder layer
(`build_roi_qp.sh` with `ROIQP_MULTIWIN=1`) as its last step, so there is no
second command and no separate base pak.

| File | Notes |
|---|---|
| `IPC_…4931…_soccercam_lan.pak` (`afba977c…`, CRC `0x38850cb2`) | **Superseded by 4932 on 2026-11-30. Flashed 2026-11-29** (48 s upload, back up in 88 s). The development build: the measurements and the shell-side checks of this firmware were made on it. Built at `00f028e` with `SOCCERCAM_ROOTSHELL=lan` and the 4921 pak's own arguments (20480 kbps, 20 GiB reserve, 60 s rollover, the same login and home routers). Against 4928 the root filesystem differs in exactly four files: `S39_Bitrate` and `/etc/soccercam_bitrate.conf.default` (new), `S99_NetState` (the two changes below, and nothing else; the login and home-router lines are identical) and `/etc/soccercam_build`; `app` is byte-identical. **New in it:** `S39_Bitrate` (35 Mbps while recording, the camera's own rate otherwise; `bitrate=S39(mbps=35,min_qp=25)` in `build.txt`); `S99_NetState` leaves the day's recording folder in place after the home clean-up (the recorder does not recreate it and wrote nothing afterwards) and treats `home_macs.txt` as additions to the built-in routers. Before the flash: every gate; all four daemon tests under the camera's own busybox `ash` with the scripts taken out of this pak (42, 68, 42 and 14 checks). **On the camera:** `build.txt` names it; `S37_RoiQp`, `S38_FieldRoi`, `S39_Bitrate`, `S99_NetState` running; the installed `S39_Bitrate` and its default have the md5 of the source; went `home`, recording disabled, rate control at 41943040, no stub left by the boot. The installed `S39_Bitrate`, run as a second copy on a stand-in recording signal, took the encoder to 35 Mbps, to 30 with a floor of 22 from a file, and back. `home_macs.txt` with only a foreign address: stayed home, no recording in 100 s. Two recordings with a clean-up between and no reboot: both wrote a file, the folder stayed. A one-minute 35 Mbps recording decodes cleanly. Details: `training/docs/EXPERIMENTS.md`, EXP-ENC-15. Was left with the hook off, the bands off, no `bitrate.conf` on the card (so the baked 35 Mbps applies when it records). |
| **`IPC_…4932…_soccercam.pak`** (`a6c886b4…`, CRC `0x7b1bda1e`) | **CURRENT ON THE CAMERA. Flashed 2026-11-30** (48 s upload, back up in 88 s). Built 2026-11-29 at `00f028e`, the same build as 4931 with `SOCCERCAM_ROOTSHELL=recovery`: identical to 4931 except `S36_RootShell` listens on 192.168.0.3 only and the manifest says so. Supersedes 4930. `runtime/camsh.py` does not reach it, so everything below was read over the camera's web port. **On the camera:** `build.txt` names this pak and reads `rootshell=recovery(192.168.0.3:2323)`, `commit=00f028e`, `bitrate=S39(mbps=35,min_qp=25)`; ports 2323 and 23 on the camera's network address refuse a connection (2323 was open on 4931 a few minutes earlier); `S37_RoiQp`, `S38_FieldRoi` and `S39_Bitrate` each logged a start for this boot (window off, hook off, "while recording: 35 Mbps, quantiser floor 25"); `S99_NetState` logged `home: recording DISABLED` and a clean-up with no candidates; recording is off in the camera's settings; the camera's encoder, image, recording and time settings read back identical to what they were before the flash (Eastern time with daylight saving kept). **Not checked on this build,** because there is no shell to check it with: the kernel's rate-control table, the list of running processes, the md5 of the installed scripts, and the recovery shell itself (it answers only on the address the camera keeps when its application fails to start). Left with the hook off, the bands off, no `bitrate.conf` on the card. |

`00f028e` (builds 4931 and 4932) is on the branch `firmware/full-custom-build`,
which is kept for that reason.

**Time zone, 2026-11-29.** The camera was on UTC-8 with daylight saving off,
not Eastern, so every recording name on the card up to this date is three
hours behind Eastern standard time. It was not a flash that did it: recording
names against file times give -8.00 h on 2026-08-22, on 2026-11-28, on build
4928 before the 4931 flash and on 4931 after it, and nothing in `builds/`,
`runtime/` or `flash/` touches the time settings (`flash_pak.py` sends
`restoreCfg: 0`; the encoder settings also came through the flash unchanged).
A comment written into the recording daemon on 2026-06-30 describes the UTC
day turning over at about 20:00 local, which is Eastern daylight time, so the
change happened between then and 2026-08-22. The camera was unresponsive and
on a bench from 2026-08-16 (`docs/BRICK_POSTMORTEM.md`); whether its recovery
reset the settings was not established. Set to Eastern with daylight saving
on 2026-11-29 through the camera's normal settings.

## "ROI/QP" firmware — superseded by the full build above (4928 was on the camera until 4931)

Build: `ROIQP_MULTIWIN=1 SOCCERCAM_COMMIT=<hash> bash builds/build_roi_qp.sh <4921 pak> <out>`
for 4923 and later; without `ROIQP_MULTIWIN=1` the result is a one-window pak
with no `S38_FieldRoi` (that is 4922). Every one of these layers on the 4921
stitchcal pak and touches `rootfs` only.

| File | Notes |
|---|---|
| `IPC_…4922…_roiqp.pak` (`057957af…`, CRC `0x978c75ce`) | **Superseded on the camera by 4923 on 2026-11-28. Flashed 2026-11-27** (46 s upload, back up in 96 s). `build.txt` names it; `device`, `router`, `recorder` up; `kflow_videoenc` loaded; `S37_RoiQp` running; netstate went `home`, recording disabled. **`setroi` now echoes `QP = -6, QPMode = 1`** where 4921 echoed 0/0, and the window measurably moves bits in the picture (EXP-ENC-08). One defect: with the default disabled config the daemon logs nothing, because its only message is written before the SD card mounts (fixed in the source after this build; 4923 carries the fix). 4921 + the 26-byte `setroi` format-string fix in `kflow_videoenc.ko` + `/etc/init.d/S37_RoiQp` + a **disabled** `/etc/soccercam_roi.conf.default`. With no `roi.conf` on the card the daemon writes nothing to `/proc`, so the only live change is the patched module. commit `9b94af3 (now a08baf5)`. |

| `IPC_…4923…_roiqp_multiwin.pak` (`4cc834b5…`, CRC `0xb798f50c`) | **Superseded by 4924 the same day. Flashed 2026-11-28** (47 s upload, back up in 88 s). `build.txt` names it (`roiqp=S37+kflow_videoenc_setroi_fix+multiwin`, `roiqp_commit=a2b4c9f (now 2e2e377)`); `device`, `router`, `recorder` up; `kflow_videoenc` loaded; recording disabled; no oops in `dmesg`. `roi.log` now has its start line (`waited 4s for the SD card`) and `config disables the window; none applied, encoder untouched` — the 4922 logging defect is gone. On the real kernel: `setroi` on indexes 0, 3 and 9 each echo their own QP and rectangle; indexes 10, 999999999 and -1, and path 7, print the echo and then change nothing the camera notices (same PIDs, clean `dmesg`) — the refusal itself is silent, as written. Two windows are held independently in the picture (EXP-ENC-09). 4921 + everything in 4922 + `ROIQP_MULTIWIN=1`: the `setroi` handler honours `RoiIndex` (ten windows) and refuses an index above 9. Twenty instructions and nine relocation entries in `kflow_videoenc.ko`; see `docs/ENCODER_ROI_QP.md` section 4b. `verify/test_setroi_patch.sh <pak> multiwin` executes the handler from this pak under qemu: 20/20. Its `S37_RoiQp` also clears all ten windows on disable and waits for the SD card before its first log line (the 4922 defect). Rebuilt 2026-11-27 after the 4922 session; commit `a2b4c9f (now 2e2e377)`. |

| `IPC_…4924…_roiqp_multiwin.pak` (`ed09a7c4…`, CRC `0xc0ccad21`) | **Superseded by 4925 the same day. Flashed 2026-11-28** (47 s upload, back up in 88 s). `build.txt` names it (`roiqp_commit=3031aac (now b7db25a)`); the installed `S37_RoiQp` has the md5 of the source; processes up, recording disabled, clean `dmesg`; start line reads `ten-window module`. Driven through `roi.conf` on the camera: three `winN=` bands applied with three matching kernel echoes; dropping the middle band sent a disable for window 1 (seen in `dmesg`; the daemon does not log its clears); a window past the bottom of the frame was `REJECTED` and everything reverted; the one-window form still applies; `enable=0` cleared all ten. Same PIDs throughout. The picture was not re-measured on this build (the module is byte-identical to 4923, where it was). 4923 with a new `S37_RoiQp`: `roi.conf` takes `winN=x,y,w,h,qp` lines for up to ten windows (the one-window keys still work), a config needing more than window 0 is refused unless `/etc/soccercam_build` says `multiwin`, and a write the kernel does not echo back as sent reverts the encoder to stock instead of only being logged. Checked by unpacking both: against 4923 the root filesystem differs in exactly two files, `S37_RoiQp` and `/etc/soccercam_build`; `kflow_videoenc.ko` and every other section are byte-identical. `verify/test_setroi_patch.sh <pak> multiwin` passes. `verify/test_roiqp_daemon.sh` (27 checks against a model of the three module variants; also passes under the camera's own busybox `ash` in qemu) now runs as a gate inside the builder. Default config still `enable=0`. commit `3031aac (now b7db25a)`. |

| `IPC_…4925…_roiqp_fieldhook.pak` (`700e7fde…`, CRC `0xfc579394`) | **Superseded by 4926 the same day. Flashed 2026-11-28** (47 s upload, back up in 96 s). `build.txt` names it (`fieldroi_hook=S38(auto=0)`); the installed hook has the md5 of the source; processes up, recording disabled, clean `dmesg`; `fieldroi.log` reads `auto=0: the hook is off and roi.conf is not touched`. With `auto=1` and the manual trigger the whole chain ran on the camera (login from `S99_NetState`, two looks, bands installed in 180 s, applied by `S37_RoiQp`) — **on a scene that was not a field** (EXP-ENC-12): the hook's checks do not establish that. Left with `auto=0` and the bands off. 4924 plus `/etc/init.d/S38_FieldRoi` and `/etc/soccercam_fieldroi.conf.default` (`auto=0`): the hook that finds the field when recording starts (60 s settle wait, then two detections in a row within 96 rows, else stock; EXP-ENC-12). Checked by unpacking both: against 4924 the root filesystem differs in exactly three things, those two files and `/etc/soccercam_build` (`fieldroi_hook=S38(auto=0)`); `S37_RoiQp`, `kflow_videoenc.ko` and every other section are byte-identical. `test_setroi_patch.sh … multiwin` passes; `test_roiqp_daemon.sh` and `test_fieldroi_hook.sh` ran as build gates. The hook reads its login from the `S99_NetState` already in the root filesystem. commit `11f01c9 (now 43fef8e)`. |

| `IPC_…4926…_roiqp_fieldhook.pak` (`23378b79…`, CRC `0x53113de0`) | **Superseded by 4928 on 2026-11-29. Flashed 2026-11-28** (48 s upload, back up in 96 s). `build.txt` names it (`roiqp_commit=470b23d (now 81f42aa)`, `fieldroi_hook=S38(auto=0)`); the installed `S37_RoiQp` and `S38_FieldRoi` have the md5 of the source; both running; `device`, `router`, `recorder` up; recording disabled; clean `dmesg`; rate control at 41943040. 4925 with the review fixes listed below and a hook that keeps looking while the recording runs (EXP-ENC-13). Checked by unpacking both: against 4925 the root filesystem differs in exactly four files, the two daemons, `/etc/soccercam_fieldroi.conf.default` (gains `relook_secs=900`) and `/etc/soccercam_build`; the kernel module and every other section are byte-identical. The first pak made by the builder with its new gates: the patched handler taken from the finished pak ran under qemu (`multiwin: passed`) and the CRC gate matched. Both daemon tests passed as build gates (42 and 65 checks) and again under the camera's own busybox `ash`, with the scripts taken out of this pak. **On the camera:** a three-band `roi.conf` with no newline after its last line applied all three bands (three matching kernel echoes) after seven confirmed clears; `win0=0,0890,…` was `REJECTED` as malformed, all ten windows were cleared and confirmed, and the daemon was still running; a repeated key was `REJECTED`; `enable=0` left the encoder untouched. The hook, switched on and triggered by hand while the camera looked at a television showing a dark web page (the scene 4925 installed bands for), took five looks, refused each (`the outline does not follow the picture`, 0.00 to 0.07 of a shift) and left the encoder at stock; with a pitch clip on the television it refused again (0.34 to 0.39), and in that second session the web page itself scored 0.34 to 0.38, against a line of 0.45. Its installing and re-looking paths have not run on hardware: nothing the camera sees at home is accepted any more. Left with the hook off and the bands off. |

| **`IPC_…4928…_roiqp_fieldhook_lan.pak`** (`fff3851e…`, CRC `0x2c1a4a76`) | **Superseded by 4931 the same day. Flashed 2026-11-29** (back up in 88 s). The first pak whose base came from `build_soccercam.sh`: this ROI/QP layer on base 4927 (below), built at `a7f0d3f` with `SOCCERCAM_ROOTSHELL=lan`. `build.txt` names it and reads `variant=soccercam`, `rootshell=lan(0.0.0.0:2323)`; the installed `S37_RoiQp` and `S38_FieldRoi` have the md5 of the source; both running; `device`, `router`, `recorder` up; recording disabled; clean `dmesg`; rate control at 41943040; seam-calibration hook ran (`no anchors.txt`, mesh left at factory); no stub recording was left by the boot. Against 4926 the root filesystem differs in exactly four files: `S36_RootShell` (the address is a line the builder sets), `S38_FieldRoi`, `/etc/soccercam_build` and `recover_mp4`; `app` is byte-identical. Before the flash: both daemon tests under the camera's own busybox `ash` with the scripts taken out of this pak (42 and 68 checks), and `verify/test_recover_mp4.sh` on a recording fetched from this camera's card (clean orphan byte-exact, audio PCM bit-identical, power-cut orphan recovered). **On the camera:** the hook, triggered by hand, kept its snapshot in `/tmp/fieldroi/` (0.8 MB of a 5 MB tmpfs), wrote nothing to the card but its log, refused the room five times (0.24, 0.16, 0.12, 0.04, 0.06) and left the encoder at stock, with no snapshot left afterwards; at boot it removed the three working files 4926 had left on the card, and the old snapshot's address returns 404. Left with the hook off and the bands off. |

| `IPC_…4930…_roiqp_fieldhook.pak` (`e66bc199…`, CRC `0x44501f01`) | **Built 2026-11-29, NOT flashed.** The same layer on base 4929: identical to 4928 except `S36_RootShell` listens on 192.168.0.3 only (`rootshell=recovery(192.168.0.3:2323)`) and the manifest says so. This is the one to flash before the camera goes somewhere its network is shared; with it nothing can be written to the card remotely. Whether the shell really binds that address at boot, and only there, has not been seen on hardware. |

**Where the commits baked into these builds live.** Pull requests are
squash-merged, so the commit a pak records is not on `main`. `81f42aa` (build
4926) is on the branch `firmware/field-hook-recheck`; `a7f0d3f` (builds 4927 to
4930) is on `firmware/one-builder`. Both branches are kept for that reason. Do
not delete them.

**The detector is not in the pak.** It lives on the SD card: `/mnt/sda/soccercam/bin/fieldroi` (md5 `dbe026cf…`, built from `fieldroi/fieldroi.c` at the same commit), `field_outline_v2.frw` (md5 `5756d056…`) and `fieldroi.md5`, the checksums the hook checks them against. To replace one: push it, then rewrite `fieldroi.md5` from the copies it came from. On the camera the new binary accepted a Lakefront game frame (rows 191..1417, follow 1.13, as on the PC) and a Hilton turf frame (158 s at `nice 19`, follow 0.53, lowest MemAvailable 92 MB).

**What 4926 has that 4925 did not (review fixes, 2026-11-28):**
`S37_RoiQp` (a last line without a newline now counts; leading zeros
and repeated keys are rejected; every clear is checked against the kernel's
echo and an unconfirmed clear is retried; the applied encode path is
remembered), `S38_FieldRoi` (its own bands are turned off when it is switched
off, rejected or at boot; only this boot's recording state counts; the trigger
file is always used up; writes to `roi.conf` are checked; `wget` has
timeouts), and the builder itself (gate 7c executes the patched handler from
the finished pak under qemu; the CRC check is a gate; a stale output pak is
removed first; `ROIQP_MULTIWIN` must be 0 or 1). Both daemon tests pass under
dash, bash and the camera's busybox `ash` (42 and 41 checks). The revised
builder was run end to end to a scratch pak, which was thrown away: every gate
passed, and against 4925 the root filesystem differed in exactly `S37_RoiQp`,
`S38_FieldRoi` and `/etc/soccercam_build`. Each new gate was also shown to
refuse: one wrong instruction in the handler patch fails gate 7c and leaves no
pak, not even the one that was there before.

If WSL was not already running, start it first (`wsl true`): its boot-time
`systemd-tmpfiles` wipes `/tmp` under the test and it stops at "LINK FAILED".

Run before flashing any of them: `bash verify/test_setroi_patch.sh <pak> fix`
(4922) or `… multiwin` (4923, 4924, 4925). The same script on 4921 with `stock`
reproduces the original bug — the kernel's echo reads `QP = 0, QPMode = 0`.
Since 2026-11-28 the builder runs this test itself as gate 7c and writes no
pak if it fails.

**4922 only**, checked after the build by unpacking both root filesystems and
diffing them (the later builds' differences are in their rows above):
exactly four differences from 4921 — `S37_RoiQp` added, the default config
added, `/etc/soccercam_build` updated (`pak=`, `roiqp=` lines), and
`kflow_videoenc.ko` differing in 18 bytes, all inside the format string, at an
unchanged size of 573152. `loader`, `fdt`, `atf`, `uboot`, `kernel`, `ai` and
`app` are byte-identical to 4921. The home-recording gate passes.

To confirm a flash took: `curl http://<cam>/downloadfile/soccercam/build.txt`
must name the pak that was flashed (4925 now). Reflash 4921 to remove. What
was tested, in order: `docs/FAR_FIELD_BITS.md`.

## The recommended firmware — everything, with seam calibration (was "Stitchcal")

Build: `builds/build_soccercam.sh` (called `build_stitchcal.sh` until
2026-11-29; the paks below were built under that name). Everything the
comprehensive pak carries, plus `/usr/bin/lut2d_ioctl` (static aarch64: `get` /
`set` / `compose`), `/etc/init.d/S98_StitchCal`, and `S99_NetState` v3.

**The root shell is opt-in from 2026-11-29.** Every pak in the table below has
`/etc/init.d/S36_RootShell` listening on every interface with no login, because
the builder installed it unconditionally. It now installs none unless
`SOCCERCAM_ROOTSHELL=recovery` (192.168.0.3 only) or `=lan` (every interface)
is given, and the manifest says which (`rootshell=`).

| File | Notes |
|---|---|
| `IPC_…4927…_soccercam_lan.pak` (CRC `0xd22c04fd`) | **The base under 4928; not flashed by itself.** `build_soccercam.sh` at `a7f0d3f`, the 4921 pak's own arguments (20480 kbps, 20 GiB reserve, 60 s rollover, the same login and home MACs), `SOCCERCAM_ROOTSHELL=lan`, Helix AAC source at revision `0c7c67a`. Both closing gates passed. |
| `IPC_…4929…_soccercam.pak` (CRC `0xdbf56e7d`) | **The base under 4930; not flashed.** The same with `SOCCERCAM_ROOTSHELL=recovery`. |

Checked without hardware, 2026-11-29: built with the 4921 pak's own arguments
and `SOCCERCAM_ROOTSHELL=lan`, the result matches 4921 section for section and
file for file except three: `S36_RootShell` (the address is now a line the
builder sets), `/etc/soccercam_build`, and `recover_mp4` (same source and
compiler; the Helix AAC source is fetched at build time, here revision
`0c7c67a` of 2026-11-16, and what 4921 used was not recorded). With the
variable unset the pak has no `S36_RootShell` and no init script that starts
`tcpsvd`, and is byte-identical to the `none` build. Any other value is refused
before anything is written. Both closing gates pass in every mode.

The point of baking it once is that **a calibration is then a file drop, not a
reflash**: `/mnt/sda/stitchcal/anchors.txt` is a few hundred bytes and the hook
composes it onto whatever factory mesh the firmware generated that boot. With no
`anchors.txt` the hook exits 0 and the mesh stays factory, so the pak is a safe
no-op on an uncalibrated unit.

Two gates run inside the builder and both refuse rather than warn: the boot chain
(`loader`, `fdt`, `atf`, `uboot`, `kernel`) must be byte-identical to stock —
enforced inside `pak_repack.repack()` before assembly and long before the CRC is
computed — and `verify/check_recording_default.sh` must pass.

| File | Notes |
|---|---|
| **`IPC_…4921…_stitchcal.pak`** (`7514d015…`, CRC `0x317cfb07`) | **The base of the ROI/QP builds above; on the camera until 2026-11-27, when 4922 replaced it.** 4920 + **`S99_NetState` v3: periodic segment rollover.** The camera finalises an MP4 only when recording *stops* — it pre-allocates the `moov` at the front of the file and fills it on close — so an abrupt power cut loses the **entire session**, not a truncated tail. Observed 2026-08-22: a ~435 MB main stream was **absent from the card**, `df` confirming the space was never consumed; only the sub-stream survived. v3 therefore toggles recording off→`sync`→on every `ROLLOVER_SECS` **while away**, bounding the loss to one interval. Default **60 s**, retunable with a file drop at `/mnt/sda/netstate/rollover_secs` (0 disables, 15 s floor). Also **releases API sessions** (`Logout`) — see below. Builder gates the three invariants (logout present, `do_rollover` away-guarded, `sync` inside it). |
| `IPC_…4920…_stitchcal.pak` | superseded — 4919 + **idempotent hook.** Re-running S98 within one boot composed the correction onto its *own output* and silently doubled the shear (3 px → 6 px) while the log read healthy. The hook now records a signature of what it wrote and, on recognising it, composes from the saved baseline instead. Verified on camera: three consecutive runs all produce mesh crc `0bf0934f`. |
| `IPC_…4919…_stitchcal.pak` | superseded — first build whose hook actually ran. 4918 + **wait for `/mnt/sda` before reading config** + `S36_RootShell` restored. **On-camera validated:** S98 applied a ±3 px calibration 38 s into boot, read-back ok, and the correction was visible in a snapshot. |
| `IPC_…4918…_stitchcal.pak` | superseded, and instructive. Gates passed, flashed clean — and the hook **did nothing, silently**. `rcS` does `mount -a` then runs `S*`, but `/mnt/sda` is `/dev/hd/sda1`, mounted later by the app; S98 checked for `anchors.txt` first, found none, and could not even log it because `/` is read-only squashfs. It also dropped `S36_RootShell` (the comprehensive builder never installed one), taking tcp/2323 with it. |

Known gap: `commit=` in the manifest reads `unknown` unless `SOCCERCAM_COMMIT` is
set, because `git rev-parse` refuses a `/mnt/c` worktree from WSL (dubious
ownership). Pass it explicitly.

### Segment rollover (v3) — measured, not assumed

Measured on the camera at build 4920 before the v3 build, driving `SetRecV20`
over HTTP with the exact call shape the daemon uses (login → set → logout):

| What | Measured |
|---|---|
| Natural rollover without intervention | **none** — one file grew for 3+ min hands-off |
| Toggle cost, off→`sync`→on, no settle delay | **0.62 s** end to end |
| Frames lost per rollover | **zero** |
| Content *duplicated* per rollover | **≈0.50 s (~10 frames @ 20 fps)** |

Over 10 consecutive rollovers, segment **start** times (independent camera-clock
stamps) advanced 208 s while 212.98 s of content was written — a 4.98 s surplus,
i.e. the camera's pre-record buffer **backfills** the toggle rather than dropping
frames. All 11 segments probed clean: 7680×2160 HEVC, real `moov`, playable.

Two consequences drove the design:

- **60 s is cheap.** A rollover costs duplicated frames, not lost ones, so a
  tight loss bound is nearly free (~0.8 % duplicated content at 60 s). For match
  footage the cost is ~90 half-second hitches over 90 minutes; raise
  `rollover_secs` to 300 if that reads badly, or teach the downstream concat to
  trim the overlap (the duplicate frames are present, so it is recoverable).
- **Sessions must be released.** The camera caps concurrent API sessions at
  **5** (`"max session"`, rspCode −5) with a 3600 s lease. v2 logged in per call
  and never logged out — harmless at one call per home/away transition, fatal at
  one rollover a minute: the pool empties within minutes, `SetRecV20` starts
  failing `"please login first"`, and **recording stops silently**. Verified: 5
  leaked logins exhaust the pool; with `Logout`, 12/12 succeed. This was found by
  measurement, not review, and it would have made the whole feature a no-op.

Caveat not closed at home: the overlap was measured on a static indoor scene
(~1.2 Mbps actual, against the 20480 kbps cap). If the pre-record buffer is
size-bounded it may cover less at true field bitrate, in which case the rollover
degrades from ~0.5 s of overlap toward a gap of at most the 0.62 s toggle time.
Bounded and sub-second either way, but it is inference, not measurement.

## "Comprehensive" firmware — ready to flash
| File | sha256 | Notes |
|---|---|---|
| **`IPC_NT15NA416MP.4906_…REOLINK_soccercam_comprehensive.pak`** | `de5490e6…` | **Superseded long since (see the sections above); it was the recommended pak in 2026-06.** 4904 **+ netstate home-stub cleanup fix.** `clean_home_stubs` built its `Mp4Record/<date>` path from the shell's `date` (UTC) while the camera names those dirs in **local** time, so after ~20:00 local it scanned the wrong (next-UTC-day) dir and never deleted the home boot stub. Now scans **every** date subdir and deletes only files with **mtime ≥ this boot's epoch** (timezone-independent), catches **sub-stream `RecS09`** stubs the old two-dir scan missed, and logs each `rm` + a re-`stat` confirming the file is gone. **On-camera validated 2026-06-30:** a boot stub (main+sub) was found (`candidates=2`) and deleted with `removed -- gone after rm`; 665 pre-boot recordings untouched. commit `6830e54 (now e3d1325)`. |
| `IPC_…4904…` | `9453eb6a…` | superseded — crash-safe recovery commit (placeholder moov tag flipped to "moov" last) + `box_in` 64-bit fix are good and carried forward, but `clean_home_stubs` missed the home boot stub (UTC vs local date dir — fixed in 4906). commit `382eb7d (now 799f505)`. |
| `IPC_…4903…` | `6bfc9555…` | superseded — first build with the mmap recovery (camera has ~240 MB RAM / ~790 MB segments). **On-camera validated:** a real 790 MB orphan recovers cleanly (5993 video + 4691 audio, valid moov). commit `4ec2e28 (now 032d51b)`. |
| `IPC_…4901…` | `acf0ce7e…` | superseded — netstate/manifest fixes are good, but `recover_mp4` was still load-based (OOMs on a full ~790 MB orphan; only recovers the small ~15–20 MB clips). CRC `0x1354234d`. |
| `IPC_…4905…_debug` | (throwaway, sha `e280bf8b…`) | **debug build, not for daily use** — 4904 + the netstate cleanup fix + a passwordless root shell on tcp/9999 (`S26_DebugShell` + `/usr/bin/debug_shell`). Used to validate the cleanup fix live. **Gotcha:** the bind shell execs `sh -i`, which is non-functional over a raw socket (no tty → the session drops after the banner); verification was actually done by reading `/downloadfile/netstate/log` over HTTP (the daemon's own before/after re-stat) + driving recording via the JSON API, not the shell. A future debug shell should exec `sh` (non-interactive) instead. Reflash 4906 to remove. |
| `IPC_…4902…_debug` | (throwaway) | **debug build, not for daily use** — 4901 + a passwordless root shell on tcp/9999 (`S26_DebugShell` + `/usr/bin/debug_shell`), used to RE the camera's RAM and validate the mmap fix on-device. Reflash 4903 to remove. |
| `IPC_…4900…` | `9f245cf8…` | superseded. **Flash-verified on camera 2026-06-29** (netstate v2 + fail-enabled fixes confirmed working), but the manifest surfaced too early at boot so `build.txt` didn't appear — fixed in 4901. CRC `0x086a57e2`. |
| `IPC_…4899…` (= `BUILT/soccercam_COMPREHENSIVE_4899.pak`) | `52ed6ac5…` | prior — audio recovery; pre-manifest, `INIT_GRACE=45`, old (latching) netstate loop. CRC `0x70ef529f`. |
| `IPC_…4898…` (= `BUILT/soccercam_COMPREHENSIVE_4898.pak`) | `6e96223d…` | video-only recovery @ fixed 20 fps. **Flash-verified on the camera 2026-06-29.** |

Everything in the simple-fixes pak **plus** boot-time power-cut recovery:
- **`/usr/bin/recover_mp4`** — static aarch64 reindexer (no runtime deps). Conservative NAL-chaining walk rebuilds the **video** track from a moov-less mdat (audio bytes can't be mislabeled as video), copies hvc1/hvcC + box templates from a reference good recording on the card, appends a valid moov in place under the original `RecM09…` name. Loses ≤1 GOP (~2 s).
  - **AUDIO (4899+):** the camera interleaves strict V-A-V-A… with each audio chunk a run of raw AAC-LC frames starting exactly at the preceding video chunk's end. The same walk that skips audio to resync video yields each audio chunk's byte range; **Helix AAC** (`AACDecode`, bytes-consumed == frame size) splits them into a real `soun` trak. A plausible-size + outputSamps + stream-param filter rejects the unreferenced padding hole that trails each chunk. Static-linked `libhelixaac.a` (Helix is RPSL, fetched locally — see `recover/helix/README.md`); absent → builder falls back to `-DNO_AUDIO` video-only.
  - **Timing (4899+):** video frame spacing is derived from the **audio clock** (audio duration / N video frames) instead of a fixed FPS — the recorded rate varies with exposure (this test clip is 12.5 fps, not the configured 20), so this matches the real wall-clock duration and keeps A/V in sync. Falls back to 20 fps only when no audio was recovered.
  - **Truncation fix (4899+):** rewrites the `mdat` box size to the real (power-cut-shortened) content length + `ftruncate`s before appending moov, so players don't hunt for moov past the lost data ("moov atom not found").
  - **Validated end-to-end** (actual aarch64 binary extracted from the 4899 pak, run via qemu, decoded with ffmpeg):
    - *Clean orphan* → 432 video / 35 kf + 539 audio frames; **byte-perfect** vs reference (0/432 video, 0/539 audio size mismatches); recovered **audio PCM is bit-identical** to the reference (md5 `b0a31583…`); 0 decode errors; 34.49 s @ 12.5 fps, A/V synced.
    - *Power-cut orphan* (1.3 MB tail chopped) → 412 video / 510 audio, 0 decode errors, video 32.64 s == audio 32.64 s (best-effort: drops the partial trailing frames).
- **`/etc/init.d/S35_RecRecover`** — at boot (before the camera's scan), finds a reference, recovers each orphan in place, renames the end-time to the recovered duration so the camera's duration check passes, re-indexes as a normal `/downloadfile/` video. **Never deletes** a recoverable file; leaves unparseable ones in place.
- **`/etc/soccercam_build`** (4900+) — build manifest (variant, options, git commit), copied to `/mnt/sda/soccercam/build.txt` at boot by `S99_NetState`. Identify which firmware a camera runs over the HTTP unlock: `curl http://<cam>/downloadfile/soccercam/build.txt` (every pak otherwise reports the same stock `v3.0.0.4867` version string).

Build: `builds/build_soccercam_comprehensive.sh` (source `recover/recover_mp4.c` + `recover/helix/`, `runtime/recover/S35_RecRecover`). 4900 verified pak contents: recover_mp4 (aarch64, +x, Helix-linked 847 KB), S35_RecRecover, S99_NetState v2 (`INIT_GRACE=5` + fail-enabled retry), `/etc/soccercam_build` manifest, http unlock, bitrate 20480, reserve 20 GiB; rootfs 5.75 MB < 8 MB partition; CRC `0x1354234d` verified (4901).

Known limits: main stream (`RecM09`, H.265) only; `RecS09` sub-stream recovery is a follow-on. Audio is best-effort — a corrupt audio chunk drops that chunk's sound (video unaffected).
