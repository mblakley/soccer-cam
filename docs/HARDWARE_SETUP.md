# Hardware Setup Guide

This guide covers the physical hardware needed to record soccer games with soccer-cam.

## Compatible Cameras

### Dahua / EmpireTech 180-Degree Panoramic
- **EmpireTech IPC-Color4K-B180** (verified, recommended)
- **EmpireTech IPC-Color4K-T180**
- 180-degree field of view captures the entire pitch from the sideline
- Records to microSD card in .dav format
- HTTP API for file listing and download
- H.264 video output

### Reolink Duo 3 PoE
- **Reolink Duo 3 PoE** (verified)
- Dual-lens panoramic camera
- Records to microSD card
- H.265 (HEVC) video output
- Downloads use native Baichuan protocol (HTTP download API has a firmware bug)
- Requires `baichuan_port = 9000` in config

### Adding Other Cameras
Soccer-cam has a modular camera system. See [ADDING_A_CAMERA.md](ADDING_A_CAMERA.md) for how to contribute support for new camera types.

## Parts List

| Item | Approx. Cost | Notes |
|------|-------------|-------|
| 180-degree security camera | ~$120-230 | See compatible cameras above |
| Tall tripod or mast (12-15 ft) | ~$150-200 | Taller = better angle |
| 128GB+ microSDXC card | ~$20 | For camera recording storage |
| PoE+ (802.3at) injector with 12V DC input | ~$35-50 | Powers the camera through the ethernet cable; the cheaper injectors need a wall outlet; the ReoLink Duo 3 PoE needs standard 802.3af PoE, and the kit's 802.3at (PoE+) injector powers it with headroom |
| Portable battery pack | ~$30-80 | Powers the PoE injector at the field (there is no outlet at a pitch) |
| Outdoor-rated ethernet cable, at least as long as the mast is tall (15 ft+) | ~$10-30 | Injector's PoE Out port to the camera's waterproof connector; the 1 m cable in the box is too short |
| Universal pole mount bracket | ~$10 | Bought separately; holds the camera on the mast and tilts it down toward the pitch |
| (Optional) Portable Wi-Fi router | ~$30-50 | Only to check the framing from your phone |
| (Optional) Braided cable sleeve | ~$10 | Cable management |

**Total: about $400-600**

## Physical Setup

1. Insert the microSDXC card into the camera
2. Fix the pole mount bracket to the top of the mast; the camera bolts to it through the threaded hole on its underside
3. Tilt the bracket so the camera looks slightly down toward the field
4. Run the ethernet cable from the camera down the mast to the PoE injector's PoE Out port
5. Connect the battery pack to the PoE injector's 12V DC input

### Optional: Field Preview Setup
1. Connect the portable router to the PoE injector's LAN In port
2. On your phone, connect to the router's Wi-Fi
3. Open a browser and navigate to the camera's IP address
4. Log in and use the live preview to aim the camera

## Camera Configuration

### On the Camera
- Leave its network settings alone: soccer-cam finds the camera again if your router gives it a new address
- Reolink: soccer-cam's setup sets recording, quality, clock and picture for you (see [GETTING_STARTED.md](GETTING_STARTED.md))
- Dahua / EmpireTech: in the camera's web page, enable **auto-record on power-on** and use the **highest bit-rate and FPS** available
- **Disable AI features** (object detection, etc.) -- these reduce frame rate

### In soccer-cam config.ini

Setup writes this for you. By hand, for a Dahua camera:
```ini
[CAMERA.field]
type = dahua
device_ip = 192.168.1.100
username = admin
password = your_password
```

For a Reolink camera:
```ini
[CAMERA.field]
type = reolink
device_ip = 192.168.1.100
username = admin
password = your_password
baichuan_port = 9000
```

## Game Day Workflow

### Before the Game
1. Set up the tripod at center field, 15-20 feet outside the touchline
2. Extend the tripod to maximum height
3. Power on the battery pack
4. (Optional) Use phone preview to verify the camera captures the full field
5. Adjust camera position if needed -- both near corners should be visible

### After the Game
1. Power off the battery pack (stops recording)
2. At home, connect the PoE injector's LAN In port to your router
3. Power the PoE injector (battery pack or wall adapter) to start the camera
4. Run soccer-cam -- it will detect the camera, download recordings, and process them
5. Once downloads complete (check logs or NTFY notification), you can unplug the camera

### Networks
At home the camera plugs into your router and gets its address from it. At the field it needs no network: it records with or without one. If you use the optional wireless router for a phone preview, the camera gets an address from that router while it is there, and when you plug it back in at home your home router gives it one again and soccer-cam finds it by itself. No router settings need to match.

## Weight Reduction Mod

The camera base is heavy and causes wobble on tall tripods. You can remove it:

1. Cut the ethernet cable near the female connector inside the base
2. Crimp a new RJ45 male connector (10/100 spec -- only 4 wires needed)
3. Pull the cable through the base hole
4. Unbolt the base, remove it
5. Use a male-to-male ethernet adapter to reconnect
6. Reassemble without the base

This significantly reduces wind-induced wobble at maximum tripod height.

## Storage Requirements

- Each hour of 180-degree 4K footage is approximately 5-8 GB
- A typical 90-minute game produces 8-15 GB of raw footage
- After combining and trimming, the final video is smaller
- Recommended: at least 50 GB free on your processing PC
- Configure minimum free space: `[STORAGE] min_free_gb = 2` in config.ini
