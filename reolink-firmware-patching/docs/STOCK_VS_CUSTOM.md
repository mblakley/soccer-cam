# Stock firmware against custom firmware

*2026-11-29. Reolink Duo 3 PoE, stock `v3.0.0.4867_2505072124`. "Custom" means a
pak built by `builds/build_soccercam.sh`, one command. The camera this was
written on ran build 4931, which is exactly that with a development shell; since
2026-11-30 it runs 4932, the same build without one.*

Every row is something a camera owner would notice. The status column says how
far each has got:

- **Shipped**: in the recommended builder, running on the camera.
- **Proven**: shown to work on the camera, not in any build.
- **Experimental**: has its own builder; not in the recommended build.

Only what has been measured or run is claimed. Where a row has never met a real
game, it says so.

## What you get

| | Stock | Custom | Status | Evidence |
|---|---|---|---|---|
| Downloading a recording over HTTP | broken; about 1 Mbps where it works at all. Software falls back to the vendor's protocol at about 14 Mbps | about 86 Mbps, the limit of the camera's 100 Mbit port | Shipped | `docs/REOLINK_FIRMWARE_PATCH.md` (repo root), timing table |
| Highest main-stream bitrate you can select | 12288 kbps | 20480 kbps | Shipped | read back from the camera's own settings list on build 4928 (`…, 10240, 20480`) |
| Bitrate of the recording | at most 12288 kbps | **35 Mbps while it records**, set by the camera itself; its own rate the rest of the time. A file on the SD card changes it (21 to 45 Mbps) or switches it off | Shipped | `training/docs/EXPERIMENTS.md` EXP-ENC-14, EXP-ENC-15: recorded as asked up to 45 Mbps; 88 minutes with rollover. **Not shown on a game** |
| Recording when you are at a field, not at home | you switch recording on and off yourself | starts by itself on any network that is not your home router's, and stays off at home | Shipped | `runtime/netstate/S99_NetState_v3.template`; seen switching off at home after every flash in `builds/BUILD_LOG.md` |
| The junk clip recorded while the camera boots at home | kept | deleted | Shipped | `builds/BUILD_LOG.md`, build 4906; seen removing test clips on 2026-11-29 (EXP-ENC-14) |
| Last segment of a game when the card is full | lost: the camera keeps 500 MiB free, less than one 780 MB segment | the camera keeps 20 GiB free | Shipped | cause and patch in `docs/FIRMWARE_PATCH_NOTES.md`, "Patch v20". No full-card game after the fix is on record |
| A power cut during a game | the whole recording since it started is lost: the file is only made playable when recording stops | the file is closed and reopened every 60 s, so at most a minute is at risk | Shipped | `builds/BUILD_LOG.md`, "Segment rollover (v3)": 0.62 s per rollover, no frames lost, about half a second duplicated, on a still indoor scene |
| The clip that was being written when the power went | discarded | rebuilt at the next boot: video, and audio where it can be recovered | Shipped | `verify/test_recover_mp4.sh`; a real 790 MB orphan recovered on the camera (`BUILD_LOG.md`, build 4903); passed again on a recording from this camera on 2026-11-29 |
| The seam where the two lenses meet | fixed at the factory | a correction you measure once and drop on the SD card, re-applied at every boot | Shipped | `docs/STITCH_CALIBRATION.md`; a ±3 px correction applied and seen on the camera (`BUILD_LOG.md`, build 4919). This camera has no calibration on its card yet |
| Telling which firmware a camera runs | version string only | `http://<camera>/downloadfile/soccercam/build.txt` names the build and what is in it. The camera's own Info page still shows the stock version | Shipped | read on every flash in `builds/BUILD_LOG.md` |
| Spending more of the bitrate on part of the picture | not possible: the encoder's region command loses its settings | ten regions, each with its own quality offset; with the stream at a fixed rate, detail moves into them | Shipped | `docs/ENCODER_ROI_QP.md`; EXP-ENC-08, EXP-ENC-09 |
| Putting those regions on the pitch by itself | not applicable | the camera finds the field in its own snapshot and sets three bands over it, far side strongest; it keeps checking while it records | Shipped, **switched off** | EXP-ENC-10 to EXP-ENC-13. Accepts all 72 frames tried from 24 recorded games and refuses blank scenes; **has never run at a real pitch** |
| Frame rate at full resolution | 19.86 fps delivered | 21.18 fps | Experimental | `docs/FPS_CEILING.md`; `builds/build_fps_demo.sh` |

## What it costs

| | Stock | Custom |
|---|---|---|
| Who can download recordings | someone with the camera's login | **anyone on the camera's network, no login**, if they know or guess a file's path. This is how the faster download works |
| The camera's admin password | in the camera | **also inside the firmware file you built**, in plain text. Never share that file |
| Remote root shell | none | none by default. A build made for development can include one with no login (`SOCCERCAM_ROOTSHELL=lan`); builds 4921 to 4931 on the author's camera had it; 4932, on it since 2026-11-30, does not |
| Space on the card | 5.5 GB an hour at 12288 kbps | 15.8 GB an hour at 35 Mbps (9.4 at 20480 kbps). A 256 GB card, with the 20 GiB the camera keeps free, holds about 15 hours instead of 25 at 20480 kbps |
| Missing frames | not measured on stock firmware | a recording now and then lacks a single frame, at any rate: 4 in 15 minutes at the camera's own rate in one sample, 5 in 38 minutes at 35 Mbps, about three times as many at 40 and 45. No rate tested recorded for long with none missing |
| Watching live while it records at the higher rate | fine | the live view starts to lose frames above about 35 Mbps; the recording does not |
| What the file says it is | within its declared H.265 level | above 25 Mbps the stream exceeds the level it declares (5.0, Main tier). ffmpeg decodes it; other players were not tried |
| Vendor support and updates | yes | no. You flash a file the vendor did not make; going back means flashing the stock file again |
| Risk when flashing | the vendor's | the boot chain is left byte-identical to stock and the build refuses to finish otherwise. One build that broke the camera's main application took it off the network for a time (`docs/BRICK_POSTMORTEM.md`); nothing in the recommended builder patches that application's code |

## Not yet shown on a real game

- **The field bands.** Their effect is measured on a stand-in encoder on one
  two-second clip, and on the camera's encoder filming a television. Not on a
  recording of a game.
- **The field detector on the camera's own snapshot of a pitch.** It has read
  frames from recorded games, never a snapshot taken at one.
- **More than 20480 kbps.** The scene was a still room made to demand bits,
  for 88 minutes with rollover every minute. What 35 Mbps does to the far side
  of a pitch is not measured, and neither is the rate the camera actually
  reaches on a pitch: the encoder stops spending once the picture is as good
  as its quality floor allows, so 35 is a ceiling, not a promise.
- **Rollover on a game.** Measured on a still indoor scene only, up to 45 Mbps.
- **A snapshot taken while the camera records.**

## Not firmware

These come up in the same conversations but are settings on either firmware:
exposure mode, shutter and gain (`runtime/set_exposure.sh`), and the keyframe
interval (1x or 2x through the normal settings).
