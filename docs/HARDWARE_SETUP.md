# Hardware Setup Guide

This guide covers the hardware for recording soccer games with soccer-cam: a
Reolink Duo 3 PoE on a tall mast at midfield, powered from a battery through
one Ethernet cable.

## The Camera

### Reolink Duo 3 PoE (the build this guide describes)
- **Reolink Duo 3 PoE**: 16 MP, two lenses, 180-degree view of the whole pitch from one spot
- Powered over its Ethernet cable (PoE): one cable from the ground to the camera carries power and video
- Records to its own microSD card as soon as it has power; no network needed at the field
- Main stream 7680x2160 at up to 20 fps, H.265 (HEVC)
- soccer-cam's setup configures recording, video quality, clock and picture for you (see [GETTING_STARTED.md](GETTING_STARTED.md))
- Downloads use the camera's native Baichuan protocol on port 9000 (`baichuan_port`, default 9000), because the HTTP download API is broken on some firmware versions
- Optional custom firmware from a separate project, [reolink-duo3-tweaks](https://github.com/mblakley/reolink-duo3-tweaks), raises the bitrate ceiling; the camera works fully on stock firmware

### Other cameras
The EmpireTech IPC-Color4K-B180 and IPC-Color4K-T180 (Dahua) also work; see
[History](#history-the-original-empiretech-build) below. soccer-cam has a modular
camera system: [ADDING_A_CAMERA.md](ADDING_A_CAMERA.md) shows how to add support
for another camera.

## Parts List

| Item | Approx. cost | Notes |
|------|-------------|-------|
| Reolink Duo 3 PoE | ~$120-230 | Often on sale near $140; list price about $190-230 |
| Tall tripod or mast, 12-15 ft | ~$150-200 | A "light stand" or "mast tripod"; photography tripods are too short. For example the RAUBAY TT480 ($199.99 list), which extends to 16 ft |
| Universal pole mount bracket | ~$10 | Holds the camera on top of the stand and tilts it toward the pitch |
| PoE injector with 12V DC input | ~$35-50 | Cheaper injectors need a wall outlet and will not run from a battery. Match the camera's PoE standard (802.3af for most cameras) |
| Portable battery pack | ~$30-80 | Powers the PoE injector at the field |
| Outdoor-rated Ethernet cable | ~$10-20 | At least as long as the mast is tall: 15 ft or more, 16 ft or more with the mast fully raised. The 1 m cable in the camera's box is too short |
| 128GB+ microSD card | ~$20 | Goes in the camera |
| (Optional) Portable Wi-Fi router | ~$30-50 | Lets your phone open the camera's live view at the field to check the framing |

**Total: about $400-600, under $500 when the camera is on sale.**

## Physical Setup

1. Insert the microSD card into the camera.
2. Bolt the camera to the tilt wedge of the pole mount bracket through the threaded hole on the camera's underside.
3. Fit the bracket onto the top of the mast. The lenses face forward, tilted slightly down toward the pitch.
4. Plug the outdoor-rated Ethernet cable into the waterproof female connector on the camera's short fixed cable, and run it down the mast.

The cable chain at the field is: battery pack -> PoE injector power cable ->
PoE injector -> Ethernet cable -> camera. The injector has two Ethernet ports:
**PoE Out** sends data plus power to the camera, and **LAN In** is the network
side. As soon as the injector has power the camera boots (a small click, and the
IR LEDs flash briefly).

### Optional: field preview
1. Connect the portable Wi-Fi router to the injector's **LAN In** port.
2. Join the router's Wi-Fi on your phone.
3. Open the camera's live view (the Reolink app, or the camera's address in a browser) and check that both near corners of the pitch are in view.

## At Home: Connect the Camera

1. Plug a short Ethernet cable from the injector's **LAN In** port into your home router, and power the injector (battery pack or its own adapter).
2. Give the camera a password with the Reolink app the first time.
3. Run soccer-cam's setup and click **Scan for cameras**. It finds the camera, and its **Camera settings** step sets recording, video quality, clock and picture. Leave the camera's network settings alone: soccer-cam finds the camera again if your router gives it a new address.

Setup writes the camera to `config.ini`. By hand it looks like this:

```ini
[CAMERA.field]
type = reolink
device_ip = 192.168.1.100
username = admin
password = your_password
baichuan_port = 9000
```

## Game Day

### Before the game
1. Stand the mast at midfield, about 10 ft back from the sideline, and extend it.
2. Aim the camera across the pitch.
3. Push the battery pack's power button. The camera boots and records by itself.
4. (Optional) Check the framing with the phone preview.

### After the game
1. Power off the battery pack. The camera stops recording.
2. At home, connect the camera to your router through the injector's **LAN In** port and power it.
3. soccer-cam finds the camera, downloads the recordings and processes them. Once the downloads are done (see the dashboard or the NTFY notification), you can unplug the camera.

### Networks
At the field the camera needs no network: it records with or without one. If you
use the optional Wi-Fi router there, the camera gets an address from it, and when
you plug the camera back in at home your home router gives it one again and
soccer-cam finds it by itself. No router settings need to match.

## Storage

- On stock firmware the highest main-stream bitrate is 12288 kbps: about 5.5 GB per hour of recording, or about 8.3 GB for 90 minutes.
- Custom firmware allows 20480 kbps: about 9.2 GB per hour, or about 13.8 GB for 90 minutes.
- After combining and trimming, the uploaded videos are smaller.
- Keep at least 50 GB free on the processing computer. The minimum free space soccer-cam keeps is `[STORAGE] min_free_gb` in `config.ini` (default 2).

## History: the original EmpireTech build

soccer-cam started with an EmpireTech IPC-Color4K-B180 (a Dahua 180-degree 4K
camera) on a 16 ft tripod, powered by a 12V DC battery pack through a DC
extension cable, for under $600. The build is written up in
[Build a good enough full-field camera for under $600](https://www.reddit.com/r/SoccerCoachResources/comments/1fbbk4b/build_a_good_enough_fullfield_camera_for_under_600/).
That camera is still supported: it records H.264 `.dav` files that soccer-cam
downloads over its HTTP API. Setup finds it and saves it, but does not change its
own settings yet, so in its web page turn on recording at power-on and pick the
highest bit rate and frame rate. In `config.ini` it is `type = dahua`.
