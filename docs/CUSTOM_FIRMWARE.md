# Custom firmware for the Reolink Duo 3

Soccer Cam works with the Duo 3 on its stock firmware. Owners can also run a
custom build from a separate project,
[reolink-duo3-firmware](https://github.com/mblakley/reolink-duo3-firmware):
higher bitrate, recording that switches itself on away from home, and the
camera side of seam calibration. That repository holds the build scripts and
the notes; Soccer Cam contains none of it. Its `docs/STOCK_VS_CUSTOM.md`
compares the two builds.

This page is the contract between the two: what Soccer Cam reads from a custom
build and what it changes because of it.

## How Soccer Cam tells custom firmware from stock

Every build reports the stock version string, so Soccer Cam looks at what the
camera serves (`video_grouper/cameras/reolink.py`, `ReolinkFirmware`).

1. **The build manifest.** A custom build copies its manifest to the SD card
   at `/mnt/sda/soccercam/build.txt`. The camera serves it without a login at
   `http://<camera>/downloadfile/soccercam/build.txt`. It holds `key=value`
   lines, for example `variant=`, `pak=`, `netstate=`, `rootshell=` and
   `roiqp=`. Stock firmware answers 404 there.
2. **The bitrate list**, for custom builds older than the manifest. The
   main stream's highest selectable bitrate is 12288 kbps on stock firmware
   and 20480 kbps on custom firmware.

Soccer Cam relies on these keys:

| key | meaning to Soccer Cam |
|---|---|
| any line present | the camera runs custom firmware |
| `netstate=` (non-empty) | the camera's own daemon switches recording on and off by network (`manages_recording`) |

A custom build must keep the manifest path and the `netstate=` key stable, or
Soccer Cam will treat the camera as stock and change its recording schedule.

## What changes on custom firmware

- **Recording schedule.** When `netstate=` is present, camera setup leaves
  recording alone: the camera records whenever it is away from the home
  network. Not recording at home is expected, not a fault.
- **Encoder.** Setup never changes the encoder while a custom build is
  recording, because a change rebuilds the encode path and restarts the stream.
  The highest offered bitrate is 20480 kbps, and the result notes that a later
  build may encode above the rate the camera reports.

## Seam calibration: the optional camera add-on

The `/stitch` page measures the seam and saves a correction profile on any
Duo 3. Reading the camera's live warp mesh, writing a calibration to it and
pulling the two sensors' pre-blend layers all need a shell that only the
custom firmware opens. That code is part of the firmware project
(`vpe/stitch_apply.py`, `vpe/seam_capture.py`, `runtime/camsh.py`) and is
never installed with Soccer Cam. To enable it, clone the firmware repository
and set `SOCCERCAM_CAMERA_ADDON` to that folder in the Soccer Cam service's
environment, then restart the service.
