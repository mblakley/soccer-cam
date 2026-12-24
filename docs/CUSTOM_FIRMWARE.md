# Custom firmware for the Reolink Duo 3

Soccer Cam works with the Duo 3 on its stock firmware. Owners can also run a
custom build from a separate project,
[reolink-duo3-tweaks](https://github.com/mblakley/reolink-duo3-tweaks):
higher bitrate, recording that switches itself on away from home, and the
camera side of seam calibration. That repository holds the build scripts and
the notes; Soccer Cam contains none of it. Its `docs/STOCK_VS_CUSTOM.md`
compares the two builds.

This page is the contract between the two: what Soccer Cam reads from a custom
build and what it changes because of it.

## Stock or custom: which guide to follow

- **Step by step, for camera owners:** the ReoLink Duo 3 setup guide at
  <https://teamtechtools.com/soccer-cam/setup/reolink-duo-3> splits after setup
  into a stock firmware path (what you still set by hand, marked where custom
  firmware does it by itself) and a custom firmware path (what it adds, build,
  flash, going back to stock), with security notes.
- **Building and flashing:** the firmware project's
  [build guide](https://github.com/mblakley/reolink-duo3-tweaks/blob/main/docs/PATCHING_GUIDE.md).
- **Every difference, with evidence, what stock needs by hand, and the security
  notes:** its
  [stock vs custom page](https://github.com/mblakley/reolink-duo3-tweaks/blob/main/docs/STOCK_VS_CUSTOM.md).

After setup, a stock camera's always-on schedule records at home too. Either
let it (the oldest footage is overwritten when the card is full), or pause it
there: the tray's **Pause Recording** on Windows, or recording switched off in
the Reolink app or on the camera's web page (Settings, Surveillance, Record,
Enable Record). If you pause it, switch it back on before each game and check
in the app or on the web page that recording is on before you leave: the tray's
label starts as **Pause Recording** whenever the tray starts, whatever the
camera's state. Custom firmware built with the recommended builder switches
recording itself (its manifest has a `netstate=` line).

## How Soccer Cam tells custom firmware from stock

Every build reports the stock version string, so Soccer Cam looks at what the
camera serves (`video_grouper/cameras/reolink.py`, `ReolinkFirmware`).

1. **The build manifest.** A custom build copies its manifest to the SD card
   at `/mnt/sda/soccercam/build.txt`. The camera serves it without a login at
   `http://<camera>/downloadfile/soccercam/build.txt`. It holds `key=value`
   lines, for example `variant=`, `pak=`, `netstate=`, `rootshell=` and
   `roiqp=`. Stock firmware answers 404 there. A manifest counts only if it
   has a `pak=`, `variant=` or `build=` line; one without any of them is
   ignored, and the bitrate check below decides.
2. **The bitrate list**, for custom builds older than the manifest. The
   main stream's highest selectable bitrate is 12288 kbps on stock firmware
   and 20480 kbps on custom firmware.

Soccer Cam relies on these keys:

| key | meaning to Soccer Cam |
|---|---|
| `pak=`, `variant=` or `build=` (at least one) | the camera runs custom firmware, and the manifest is read |
| `netstate=` with a non-empty value | the camera's own daemon switches recording on and off by network (`manages_recording`) |

A custom build must keep the manifest path, one of the identifying keys and a
non-empty `netstate=` value, or Soccer Cam will not see that the camera manages
its own recording and will change its recording schedule.

## What changes on custom firmware

- **Recording schedule.** When `netstate=` has a value, camera setup leaves
  recording alone: the camera records whenever it is away from the home
  network. Not recording at home is expected, not a fault.
- **Encoder.** Setup never changes the encoder while a custom build is
  recording, because a change rebuilds the encode path and restarts the stream.
  The highest offered bitrate is 20480 kbps, and the result notes that a later
  build may encode above the rate the camera reports.

- **Files on the SD card are served without a login.** Custom builds open
  `/downloadfile/` so recordings download quickly. Anyone on the camera's
  network who can reach it and knows or guesses a recording's path can
  download that recording without the camera's password. Keep the camera off
  untrusted networks.

## Seam calibration: the optional camera add-on

The `/stitch` page measures the seam and saves a correction profile on any
Duo 3. Reading the camera's live warp mesh, writing a calibration to it and
pulling the two sensors' pre-blend layers all need a shell that only the
custom firmware opens. That code is part of the firmware project
(`vpe/stitch_apply.py`, `vpe/seam_capture.py`, `runtime/camsh.py`) and is
never installed with Soccer Cam. To enable it:

1. Use a firmware build with its network shell turned on. Builds leave it off
   by default; the firmware project's
   [build guide](https://github.com/mblakley/reolink-duo3-tweaks/blob/main/docs/PATCHING_GUIDE.md)
   says how to turn it on, and what that exposes on your network.
2. Clone the firmware repository and set `SOCCERCAM_CAMERA_ADDON` to that
   folder in the Soccer Cam service's environment, then restart the service.
   The service's account must be able to read the folder; one inside your own
   user folder needs
   `icacls "<folder>" /grant "NT SERVICE\SoccerCamService:(OI)(CI)RX"`.
   In Docker, mount the checkout into the container and set
   `SOCCERCAM_CAMERA_ADDON` to its path inside the container.
