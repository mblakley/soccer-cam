# Step-by-step: patching a Reolink Duo 3 PoE

This guide takes you from a brand-new (or stock) Reolink Duo 3 PoE to a
flashed camera running the soccer-cam patches. It is intentionally
verbose; each step is a single concrete action with a verification cue.

## What this gets you

After completing the steps below, your camera will:

- Serve recordings over HTTP at LAN wire-speed (~86 Mbps) instead of the
  stock ~1 Mbps throttle.
- Allow main-stream bitrate up to 20 Mbps (stock cap is 12 Mbps), and
  **record at 35 Mbps**: the camera raises the rate itself when it starts
  recording and puts its own back when it stops.
- Auto-toggle recording: **idle on your home network, record continuously
  on any other network** (or with no network at all). Useful for taking
  the camera between home and a portable router at a soccer field.

It also:

- **Never truncates the last segment when the card fills.** Stock keeps only
  ~500 MiB free, which is smaller than one 8K main-stream segment (~780 MB),
  so the final write fails and the segment is lost mid-game. The reserve is
  lifted to 20 GiB, so the camera's own recycler always keeps a full segment's
  worth of headroom free and the write never fails.
- **Deletes the junk "stub" clip** the camera records during the boot window
  when it powers on at home.
- **Recovers power-cut recordings at boot.** A clip cut by power loss has no
  moov index, so stock discards it. The recovery rebuilds the index in place
  — full video plus best-effort audio — so it becomes a normal, downloadable
  recording. It **never deletes** a clip it can't fully fix.
- **Closes and reopens the recording every minute while away**, so a power
  cut costs the last minute rather than the whole game.
- **Re-applies a seam calibration at boot**, if you have made one. It is a
  small file on the SD card (`docs/STITCH_CALIBRATION.md`); with none, nothing
  changes.
- **Can spend more of the bitrate on part of the picture** (ten regions, each
  with its own quality offset), and can place three such bands over the pitch
  by itself. Both do nothing until you switch them on with a file on the SD
  card (`docs/ENCODER_ROI_QP.md`); the automatic placement has not yet been
  run at a real pitch.

It does **not** install a remote shell unless you ask for one, and it does
leave two things you should know about before putting the camera on a shared
network. Both are in Step 4.

## Verified-against firmware

This tooling was developed and end-to-end verified against this exact
stock firmware (released by Reolink, May 2025):

| field | value |
|---|---|
| Model | Reolink Duo 3 PoE |
| Item number | P750 |
| Hardware version | `IPC_NT15NA416MP` |
| Firmware version | `v3.0.0.4867_2505072124` |
| Build day | `build 2505072124` |
| Stock pak file | `IPC_NT15NA416MP.4867_2505072124.Reolink-Duo-3-PoE.16MP.REOLINK.pak` |
| Stock pak sha256 | `1668c9df546b238de2a47c422d73555761cf4812af50fbb67dc2b6f5402bc235` |

The patches make byte-level edits at fixed offsets, and each builder
script `assert`s the stock-byte fingerprint before patching. **If you
have a different firmware version**, the patches will refuse to apply —
the assertion will tell you exactly which offset failed. You can either:

1. Downgrade to `v3.0.0.4867_2505072124` (known good) and patch that.
2. Re-derive the byte offsets for your version (see
   `FIRMWARE_PATCH_NOTES.md` for the reverse-engineering recipes).

If you're on a *newer* Reolink build and the stock interface still
behaves the same, the recipes in the notes should still locate the
right instructions; only the offsets shift.

## Prerequisites

### On the build machine

You need a Linux environment with a few tools. WSL Ubuntu on Windows
is what this was developed against; native Linux works the same.

```bash
sudo apt update
sudo apt install -y squashfs-tools python3 git
```

You also need the aarch64 cross-compiler and qemu (the build runs the patched
encoder code under it before it will write a pak), and — to run the recovery
self-test — ffmpeg:

```bash
sudo apt install -y gcc-aarch64-linux-gnu     # cross-compiles recover_mp4
sudo apt install -y qemu-user-static          # the build's check of the patched encoder code
sudo apt install -y ffmpeg                    # only for verify/test_recover_mp4.sh
```

Audio recovery uses the Helix AAC decoder, which is third-party RPSL source we
don't commit. Fetch it once (the build falls back to video-only if it's absent):

```bash
git clone --depth 1 https://github.com/earlephilhower/ESP8266Audio.git \
    reolink-firmware-patching/recover/helix/ESP8266Audio
```

### On the camera side

- An ethernet cable from your camera to your home network (PoE switch or
  PoE injector required).
- Camera reachable from the build machine on its IP.
- The admin password.

### Stock firmware

Download the stock `IPC_NT15NA416MP.4867_2505072124.Reolink-Duo-3-PoE.16MP.REOLINK.pak`
from one of:

- **Reolink download center**: <https://reolink.com/download-center/>
  (search by your hardware version)
- **AT0myks/reolink-fw-archive** (third-party mirror with full version
  history): <https://github.com/AT0myks/reolink-fw-archive>

Verify the sha256 matches:
```bash
sha256sum your_downloaded.pak
# expect: 1668c9df546b238de2a47c422d73555761cf4812af50fbb67dc2b6f5402bc235
```

If the sha256 does not match, you have a different version — see the
warning above.

## Step 1 — Note your home gateway MAC

This is the MAC address of the device that the camera sees as its
default gateway when it's on your home LAN. The netstate daemon uses
this to decide "I'm home, idle" vs "I'm somewhere else, record."

From any machine on the same LAN as the camera (Linux/macOS/WSL):
```bash
ip route | awk '$1=="default" {print "gateway IP:", $3}'
arp -n | grep <gateway-IP>     # the second column is the MAC
```

From Windows command prompt:
```cmd
ipconfig | findstr /i "default gateway"
arp -a | findstr <gateway-IP>
```

Write down the MAC in lower-case colon-separated form, e.g.,
`aa:bb:cc:dd:ee:ff`. You can include multiple "home" MACs (e.g., your
home router AND a known office router) — the daemon takes a space-
separated list.

## Step 2 — Clone this repo

```bash
git clone https://github.com/<your-fork>/soccer-cam.git
cd soccer-cam/reolink-firmware-patching
```

## Step 3 — Set up your camera credentials (one-time, never committed)

```bash
cp camera.env.example camera.env
${EDITOR:-nano} camera.env
```

Set `CAMERA_IP`, `CAMERA_USER`, `CAMERA_PASS` to your camera's values.
This file is in `.gitignore` and will not be committed.

## Step 4 — Build the patched .pak

There is one builder to use: `builds/build_soccercam.sh`. It makes one pak with
everything in it.

- Recordings download over HTTP at wire speed.
- The main stream can be set to 20480 kbps.
- The camera records away from home and not at home, by itself.
- A full card no longer truncates the last segment of a game.
- While recording, the file is closed and reopened every minute, so a power cut
  costs a minute and not the game.
- A recording cut off by a power cut is rebuilt at the next boot, video and
  (best effort) audio.
- Seam calibration: a small file on the SD card that the camera re-applies at
  every boot. With no such file it does nothing (`docs/STITCH_CALIBRATION.md`).
- While recording, the main stream runs at 35 Mbps instead of the 20480 kbps
  the camera's settings stop at. See "Changing the recording bitrate" below.
- Picture regions and the automatic field bands, both off until you switch
  them on.

It needs the cross-compiler, qemu and the Helix source from the Prerequisites
section.

```bash
bash builds/build_soccercam.sh \
    /path/to/stock.pak \
    /path/to/IPC_NT15NA416MP.4900_2505072124.Reolink-Duo-3-PoE.16MP.REOLINK_soccercam.pak \
    20480 \
    admin \
    YOUR_CAMERA_PASSWORD \
    20 \
    aa:bb:cc:dd:ee:ff
```

Argument order:
```
build_soccercam.sh <stock.pak> <output.pak> <kbps> <admin-user> <admin-password> <reserve-gb> <home-mac> [more-home-macs...]
```

- `<output.pak>` must keep the Reolink file-name pattern shown, or the camera
  refuses the upload.
- `<reserve-gb>` is the free space the camera keeps on the card, in GiB. Use
  16, 20 or 32.
- `<home-mac>` is the MAC address of your home router. The camera does not
  record on a network whose gateway has one of these addresses.
- No `sudo` is needed.

The build runs its checks as it goes and writes no pak unless every one
passes: the tests of each script it installs, the patched encoder code run
under qemu, the boot chain byte-identical to stock, the pak does not record at
home, and the checksum is the one the camera will compute (**"match: True"**).
It takes a few minutes.

### Three things to know before you flash it

**The pak contains your camera's admin name and password in plain text.** The
recording daemon needs a login. Never share a pak you built, and treat the
camera's SD card and network accordingly.

**Recordings can be downloaded by anyone on the camera's network, with no
login.** That is how the download unlock works: files on the SD card are served
at `http://<camera>/downloadfile/<path>`. There is no directory listing, so a
caller has to know a file's path, but the paths follow the date and time. Do not
put the camera on a network you do not trust. At a field, the camera's network
is your travel router's Wi-Fi, so give that a real password.

**There is no remote shell unless you ask for one.** Builds made before
2026-11-29 with `build_stitchcal.sh` (this builder's old name) always included
a root shell on port 2323 with no login. It is now a build-time choice:

| `SOCCERCAM_ROOTSHELL=` | what you get |
|---|---|
| `none` (default) | no shell |
| `recovery` | a shell that listens only on `192.168.0.3`, the address the camera keeps when its main application fails to start. It cannot be reached on a healthy camera. On a camera that will not come up, it is a way back in over a direct cable (`docs/BRICK_POSTMORTEM.md`) |
| `lan` | the old behaviour: a root shell with no login on every interface. For a camera you are developing on, on a network you control. `runtime/camsh.py` needs this |

```bash
SOCCERCAM_ROOTSHELL=recovery bash builds/build_soccercam.sh ...
```

With `none`, a camera whose application will not start can only be recovered by
serial cable or by whatever the camera's own recovery offers. With `lan`, anyone
who can reach the camera can run anything on it and read the login baked into
the pak. The builder says which one it built in its closing lines, and the
camera reports it at `http://<camera>/downloadfile/soccercam/build.txt`
(`rootshell=`).

### The earlier builders

`build_soccercam.sh` was built up in steps, and each step is still there as its
own script. They work, but they are not alternatives to choose between; each
does strictly less, and the first two leave the camera recording at home.

| script | what it builds |
|---|---|
| `build_http_unlock.sh` | the download unlock only |
| `build_bitrate_cap.sh` | + the 20480 kbps bitrate cap |
| `build_netstate.sh` | + the first home/away recording daemon |
| `build_soccercam_v2.sh` | + the free-space reserve and home stub cleanup |
| `build_soccercam_comprehensive.sh` | + power-cut recovery. Everything `build_soccercam.sh` does except rollover and seam calibration, and without its two closing checks |

Experimental builders (`build_fps_cap.sh`, `build_fps_demo.sh`,
`build_tge_retime.sh`, `build_roi_qp.sh`) are described in the README and in
`builds/BUILD_LOG.md`. `build_roi_qp.sh` is the encoder layer (picture
regions, field bands, recording bitrate). `build_soccercam.sh` runs it as its
last step; you do not run it yourself.

### What the builder does

1. Extract the `app` and `rootfs` squashfs sections from the stock .pak.
2. Patch the HTTP `/downloadfile/` location config in the `device` binary
   (in `app`) so files are served directly and unthrottled.
3. Patch the bitrate cap immediate in the `router` binary (in `app`).
4. Patch the free-space reserve constant in `libStorageFileManager.so`
   (500 MiB → your `<reserve-gb>`).
5. Install `S99_NetState` v3: home/away recording, home stub cleanup, and
   segment rollover while away.
6. Cross-compile `recover_mp4` (static aarch64, Helix AAC linked) into
   `/usr/bin` and install the `S35_RecRecover` boot script.
7. Cross-compile `lut2d_ioctl` and install the `S98_StitchCal` boot hook.
8. Install the root shell, only if `SOCCERCAM_ROOTSHELL` asked for one.
9. Write the build manifest, repack both squashfs sections and the .pak,
   recompute the Reolink CRC, and check the boot chain and that the pak does
   not record at home.
10. Run `build_roi_qp.sh` on the result: patch the encoder's region command in
    `kflow_videoenc.ko`, install `S37_RoiQp`, `S38_FieldRoi` and `S39_Bitrate`
    with their defaults (regions none, field bands off, 35 Mbps while
    recording), run their tests and the patched code, and write the final pak.

### Prove the recovery binary before flashing

```bash
bash verify/test_recover_mp4.sh /path/to/a_good_recording.mp4
```
This builds `recover_mp4`, simulates a clean orphan and a power-cut orphan from
the recording, recovers each, and asserts the rebuilt video+audio decode cleanly
— and, for the intact case, match the original byte-for-byte (and the audio PCM
bit-for-bit). It must end in `PASS`.

## Step 5 — Flash the patched .pak

### Option A — scripted (recommended when iterating)

```bash
python flash/flash_pak.py /path/to/output_patched.pak
```

This verifies the pak's Reolink CRC **locally before uploading anything**, then
performs the same chunked upload the web UI does and waits for the camera to
come back. It always passes `restoreCfg: 0`, i.e. it never resets your config.

Note you cannot simply POST the whole pak: the camera's nginx sets
`client_max_body_size 512k`, so a single ~25 MB request returns **HTTP 413**.
The script slices the upload into the same ~38 KB parts the web UI uses.

### Option B — web UI

1. Open the camera's web UI in your browser: `http://<CAMERA_IP>`.
2. Log in as admin.
3. Navigate to: **Settings → Maintenance → Local Upgrade**.
4. Click "Browse" / "Choose file", select your `output_patched.pak`.
5. Click "Upgrade" or "Apply".
6. Wait for the camera to reboot. This takes 1-3 minutes; the web UI
   will likely show a progress bar and then go offline briefly.
7. The camera comes back at the same IP.

**Do NOT check "Reset Configuration"** — you want to keep your existing
network/encoder/etc. settings.

## Step 6 — Verify the flash worked

Replace `<CAMERA_IP>` and `<PASSWORD>` with your values.

```bash
# 1. Get a session token
TOKEN=$(curl -s -X POST -H "Content-Type: application/json" \
  -d "[{\"cmd\":\"Login\",\"action\":0,\"param\":{\"User\":{\"userName\":\"admin\",\"password\":\"<PASSWORD>\"}}}]" \
  "http://<CAMERA_IP>/api.cgi?cmd=Login&token=null" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["value"]["Token"]["name"])')

# 2. Verify the bitrate dropdown was lifted to 20480
curl -s -X POST -H "Content-Type: application/json" \
  -d '[{"cmd":"GetEnc","action":1,"param":{"channel":0}}]' \
  "http://<CAMERA_IP>/api.cgi?cmd=GetEnc&token=$TOKEN" \
  | python3 -c 'import json,sys; ms=json.load(sys.stdin)[0]["range"]["Enc"][0]["mainStream"]; print("bitRate options:", ms["bitRate"])'
# expect to see 20480 as the last entry

# 3. Which build is this? (No login is needed for /downloadfile/ -- see Step 4.)
curl -s "http://<CAMERA_IP>/downloadfile/soccercam/build.txt"
# expect pak=<the file you flashed>, rootshell=<what you chose> and
# bitrate=S39(mbps=35,min_qp=25)

# 4. Verify HTTP unlock works (try fetching a small file from /mnt/sda)
curl -I "http://<CAMERA_IP>/downloadfile/test"
# expect HTTP 200 or 404 (file-not-found is fine — proves the path isn't 'internal')-throttled
```

Also verify the recording daemon ran:
```bash
# Wait 90 seconds after boot for the daemon to make its first decision, then:
curl -s "http://<CAMERA_IP>/downloadfile/netstate/log"
# expect lines like:
#   [<time>] state change: init -> home  (gw=<your-gw-ip> mac=aa:bb:cc:dd:ee:ff)
#   [<time>]   recording DISABLED (home, master enable=0)
```

## Step 7 — Set encoder for daily-driver consistency

Once the patches are applied, set the encoder to the verified-consistent
configuration via the web UI (or API):

- **Resolution**: 7680×2160
- **Frame rate**: 20
- **Bitrate**: 20480 kbps
- **GOP / I-frame interval**: 1× (= same as fps)

These settings produce a ~99.9%-consistent 20 fps stream with sub-ms
jitter and zero dropped frames over 65-second test windows. See
`FIRMWARE_PATCH_NOTES.md` for the consistency measurements.

## Step 8 — (Optional) Switch ISP exposure to Anti-Smearing

Reduces motion blur in fast action footage by ~half (verified A/B,
edge sharpness ~2× higher in detail-rich frames):

```bash
bash runtime/set_exposure.sh antismear
```

This is an ISP runtime setting, not a firmware patch. Persists across
reboots. Revert with `bash runtime/set_exposure.sh auto`.

## Recovery

If you ever need to roll back to stock:

1. Web UI → Maintenance → Local Upgrade → select the original stock
   `IPC_NT15NA416MP.4867_2505072124.Reolink-Duo-3-PoE.16MP.REOLINK.pak`.
2. Wait for reboot. The camera reverts cleanly.

The patched builds modify only the `app` and (for netstate/soccer-cam)
`rootfs` squashfs sections. The bootloader, kernel, and boot chain are
untouched, so the camera always comes back up to a known web-UI-flashable
state. There is no scenario in this tooling that requires UART recovery.

## Verify the card-full + power-cut fixes

These run on the camera, so verify them after a real game (or a deliberate
power-cut test). All paths are readable over the HTTP unlock.

```bash
# Power-cut recovery log (what the boot recovery did to each orphan):
curl -u admin:<PASSWORD> "http://<CAMERA_IP>/downloadfile/recover/log"
# expect, per recovered clip: "recovered N video samples ... N audio frames ... recovery OK"
```

The card-full truncation fix is **passive** — it's the raised free-space reserve,
which the firmware's own recycler enforces, so there's no daemon or log to check.
Verify it after a card-full game by confirming the **last** main-stream segment is
present and plays to the end (stock firmware would have dropped it).

To deliberately test recovery: start recording at the field, then pull power
mid-segment (the normal failure mode). On next boot the last clip — which stock
firmware would discard — is rebuilt in place and appears as a normal,
downloadable recording, a couple seconds shorter than the cut point.

If you want to confirm the recovery binary itself *before* flashing, run the
self-test in Step 4 against any good recording.

## Updating the netstate config without re-flashing

The daemon respects two runtime files on the SD card. There is **no
arbitrary-file web UI** on these cameras, and **no shell** — `S25_Net` calls
`telnetd`, but this firmware's busybox is built without that applet, so port 23
never opens (see `FIRMWARE_PATCH_NOTES.md` §5d). Create these files by pulling
the microSD card and editing it on a PC (any method that places files under
`/mnt/sda/` works):

| file | purpose |
|---|---|
| `/mnt/sda/netstate/home_macs.txt` | More home routers, **added to** the ones baked in at build time. One MAC per line; `#` starts a comment; a line that is not a MAC address is ignored. (Before build 4931 this file replaced the baked-in list.) |
| `/mnt/sda/netstate/override` | Presence (any content) makes the daemon yield. You then control recording state via UI/API as normal. Delete the file to re-engage the daemon. |
| `/mnt/sda/netstate/log` | Decision log (auto-rotates at 256 KB). Read via the HTTP unlock. |

This means you can add a second known-home network or temporarily disable the
daemon's behavior without re-flashing.

### If you replace your home router

The camera knows "home" by the router's MAC address, so a new router looks like
a field and the camera will record at home. Put the new router's MAC address
(Step 1) on a line in `/mnt/sda/netstate/home_macs.txt`. The daemon reads the
file every 30 seconds; no reboot and no rebuild. The old router's address stays
in the firmware, which only matters if you take that router to a field.

## Changing the recording bitrate without re-flashing

While the camera records, `S39_Bitrate` runs the main stream at 35 Mbps. When
recording stops it puts the camera's own rate back. To change that, put a file
at `/mnt/sda/soccercam/bitrate.conf` (start from
`runtime/bitrate/bitrate.conf.example`):

```
mbps=35
min_qp=25
```

- `mbps`: `0` leaves the stream at the camera's own setting (at most 20480
  kbps). `21` to `45` is the rate while recording.
- `min_qp`: `8` to `25`. Leave it at 25 unless you are using the picture
  regions.

It is re-read every 20 seconds. A file with a mistake in it is rejected whole
and the stream stays at the camera's own rate; the reason is in
`/mnt/sda/soccercam/bitrate.log`, which also records every rate the script set
and what the encoder reported back.

What to know about the higher rate:

- **35 is a ceiling, not a promise.** The encoder stops spending when the
  picture is as good as its quality floor allows. On a still scene the file is
  far smaller.
- **Space.** 15.8 GB an hour at 35 Mbps, against 9.4 at 20480 kbps.
- **Missing frames.** At any rate, including the camera's own, a recording now
  and then lacks a single frame. At 30 and 35 Mbps that was no more frequent
  than in the one sample at the camera's own rate; at 40 and 45 about three
  times as frequent (`training/docs/EXPERIMENTS.md`, EXP-ENC-15). That is why
  the default is 35.
- **Live view** starts to lose frames above about 35 Mbps. The recording does
  not.
- **It has not been run on a game yet.** The measurements are of a still room
  made to demand the full rate.

## Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| `build_*.sh` aborts with "router[0xXXXXXX] mismatch" | Stock pak is a different firmware version | Re-download `v3.0.0.4867_2505072124` exactly |
| Web UI rejects the patched pak | CRC mismatch (rare — would mean pak_repack.py bug) | Re-run the builder; if persistent, file an issue |
| Camera reboots but settings reverted | "Reset Configuration" was checked during upgrade | Just re-set encoder settings via web UI |
| Recordings are named hours away from when they were made | The camera's time zone is wrong. Recording files and day folders are named in the camera's local time. A flash keeps the time zone (checked across builds 4928 and 4931: same offset before and after, and `flash/flash_pak.py` asks the camera to keep its settings); a configuration reset or a recovery of a camera that would not start does not | Set the time zone and daylight saving in the camera's settings (System, Date and Time), then check the next recording's name |
| `netstate/log` shows `api_login failed` | Wrong admin password baked into the daemon | Re-build with the correct password |
| Daemon log shows `init -> away` while you ARE at home | Wrong home MAC baked in | Either re-build with the correct MAC, or write the right MAC to `/mnt/sda/netstate/home_macs.txt` (no re-flash needed) |
| Daemon never logs anything | SD card not present (logs go to tmpfs) | Insert SD card; logs will start persisting on next boot |
| `build_soccercam.sh`: "need aarch64-linux-gnu-gcc" | Cross-compiler not installed | `sudo apt install -y gcc-aarch64-linux-gnu` |
| Builder stops with "Helix AAC source absent" | Helix not fetched | Clone it per `recover/helix/README.md`, or re-run with `ALLOW_NO_AUDIO=1` to accept video-only recovery |
| Builder: "SOCCERCAM_ROOTSHELL must be none, recovery or lan" | The variable is set to something else | Unset it for no shell, or use one of the three values (Step 4) |
| `runtime/camsh.py` cannot connect to port 2323 | The pak was built without a shell, which is the default | Rebuild with `SOCCERCAM_ROOTSHELL=lan` if you need it for development |
| Builder: "`<N>` bytes not single-movz encodable" | Reserve GiB isn't a clean `movz` immediate | Use 16, 20, or 32 GiB |
| Builder: "reserve site mismatch" | Stock pak is a different firmware version | Re-download `v3.0.0.4867_2505072124` exactly |
| `recover/log` shows "unrecoverable" / "no video samples" | Clip cut before the first keyframe, or not a main-stream recording | Nothing to recover; the file is left in place (never deleted) |
| `verify/test_recover_mp4.sh` fails | Toolchain gap or a real regression | Confirm it ends in `PASS` on a known-good recording before trusting a build |
