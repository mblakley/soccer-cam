# Getting Started with Soccer-Cam

This guide walks you through everything from buying hardware to watching your first uploaded game video. Follow each step in order. It describes soccer-cam 1.0.0.

You don't need to know anything about networks: plug the camera in at home, run setup, and pick the camera it finds.

---

## Step 1: Buy the Hardware

You need a 180-degree panoramic IP camera and a way to mount and power it at the field.

### Minimum Required

| Item | Cost | Notes |
|------|------|-------|
| 180-degree IP camera | ~$120-230 | See supported models below |
| 128GB+ microSD card | ~$20 | Goes in the camera; it records to the card |
| Tall tripod or mast (12-15 ft) | ~$150-200 | Taller is better for the viewing angle |
| PoE+ (802.3at) injector with 12V DC input | ~$35-50 | Powers the camera through the ethernet cable (the cheaper injectors need a wall outlet); the ReoLink Duo 3 PoE needs standard 802.3af PoE, and the kit's 802.3at (PoE+) injector powers it with headroom |
| Portable battery pack | ~$30-80 | Powers the PoE injector at the field, for a full game |
| Outdoor-rated ethernet cable, at least as long as the mast is tall (15 ft+) | ~$10-30 | From the injector's PoE Out port up to the camera; the 1 m cable in the camera's box is too short |
| Universal pole mount bracket | ~$10 | Bought separately; holds the camera on the mast and tilts it toward the pitch |

**Total: about $400-600**

### Supported Cameras

| Camera | Type | Video Format | Notes |
|--------|------|-------------|-------|
| EmpireTech IPC-Color4K-B180 | Dahua | H.264 .dav | Recommended, verified |
| EmpireTech IPC-Color4K-T180 | Dahua | H.264 .dav | Verified |
| Reolink Duo 3 PoE | Reolink | H.265 .mp4 | Verified, dual-lens |

### Optional

- Portable Wi-Fi router (~$30-50) -- only to check the framing from your phone at the field
- Braided cable sleeve (~$10) -- keeps cables tidy

For detailed hardware assembly instructions, see [HARDWARE_SETUP.md](HARDWARE_SETUP.md).

---

## Step 2: Set Up the Camera

### Physical Setup (One-Time)

1. Insert the microSD card into the camera
2. Mount the camera on the mast with the pole mount bracket
3. At home, connect the camera's ethernet cable to the PoE injector's PoE Out port, and the injector's LAN In port to your home router
4. Power the PoE injector (from the battery pack, or a wall adapter at home); it powers the camera through the cable

There is nothing to change in your router or in the camera's network settings.

### Camera Configuration (One-Time)

**Reolink:** soccer-cam's setup (Step 3) configures the camera for you, through the camera's own settings, right after you pick it. It shows what it will set, you press **Apply**, and it shows what the camera reports for each setting afterwards:

1. **Video quality** -- the highest bitrate and frame rate the camera offers, a keyframe every 2 seconds, High profile.
2. **Sound** -- on. Soccer-Cam turns it back on if it is ever switched off in the camera. To record without sound, turn off **Record sound** under **Settings → Camera → Camera settings**.
3. **Recording** -- on stock firmware, always on: the camera then records whenever it has power, whatever the network, and overwrites the oldest recording when the card is full. On [custom firmware](CUSTOM_FIRMWARE.md) builds that manage recording themselves, the camera records by itself whenever it is not on your home network and does not record at home, so setup leaves recording alone; other builds get the always-on schedule.
4. **Clock** -- the camera keeps its time from the internet, in your computer's time zone, with daylight saving.
5. **Picture** -- an outdoor-field picture profile (you can untick it).
6. **Network address** -- left as your router gives it; there is nothing to set. If the router later gives the camera a new address, soccer-cam finds it again by itself within about an hour. (Setup offers to keep the address fixed instead, an advanced option that is off by default and needs a matching setting in your router; most people should leave it off.)

At a game: power the camera off, carry it to the field, set it up, and power it on. It records, with or without a network at the field.

On stock firmware the always-on schedule records at home too; the oldest footage is overwritten when the card is full. If you pause it at home (the tray's **Pause Recording** on Windows), switch it back on before every game, while the camera is still plugged in at home. While recording is paused, the tray icon has a red pause sign and its menu says Resume Recording. [Custom firmware](CUSTOM_FIRMWARE.md) made with the recommended builder does this by itself: off on your home network, on anywhere else.

**Dahua / EmpireTech:** setup finds the camera, checks its login and saves it, and soccer-cam finds it again if its address changes. Soccer-Cam turns the camera's sound on. It does not change this camera's other settings yet, so in the camera's web page (the address setup shows, e.g. `http://192.168.1.50`) turn on recording at power-on and pick the highest bit rate and frame rate.

On either make, **disable AI features** (motion detection, face detection, etc.) if they reduce the frame rate.

---

## Step 3: Install Soccer-Cam

### Option A: Windows Installer (Recommended)

1. Download `SoccerCamSetup.exe` from the [Releases page](https://github.com/mblakley/soccer-cam/releases)
2. Run the installer. It installs the background service (starts automatically) and the system tray app (starts on login), always in `C:\Program Files\SoccerCam`. If an earlier version was in another folder, delete that folder afterwards.
3. Setup opens in your browser (or right-click the tray icon and choose **Open Dashboard**). It asks for:
   - **Storage** -- where to save videos (the suggested folder is fine)
   - **Camera** -- click **Scan for cameras**, pick yours, and enter the camera's password
   - **Camera settings** (Reolink) -- check what setup will set and click **Apply**; if the camera is ready for games, click **Continue**
   - **Ball tracking** -- who makes the video that follows the ball. **Built in (free)** is already picked: it runs on this computer, is free, and needs no account. **AutoCam** uses the AutoCam app if you have it installed. **None** keeps only the full-field video. Change it any time under **Settings → Ball tracking**.
   - **Team Tech Tools** and **YouTube** -- optional; you can skip both and set them up later. If you manage several Team Tech Tools teams, select the team that should receive this installation's recordings and provide its game schedule.
4. Click **Save and start**. You'll see a soccer-cam icon in your system tray -- right-click it to open the dashboard and monitor progress.

**Camera passwords and Team Tech Tools.** Soccer-Cam keeps the camera password in its settings file on this computer. If you're signed in to Team Tech Tools, your account has this feature, and Team Tech Tools already has the camera (matched by serial number), the camera pages also say so: a password you type is saved to Team Tech Tools (encrypted there) once the camera accepts it, **Use the password saved in Team Tech Tools** fills it in without showing it, and **Remove saved password** (**Settings → camera**) deletes it from Team Tech Tools while this computer keeps its copy. Setup can only offer it for a camera already set up on this computer, because a camera gives its serial number only after sign-in. Without all of that, nothing changes.

### Option B: From Source (for developers)

```bash
git clone https://github.com/mblakley/soccer-cam.git
cd soccer-cam
winget install astral-sh.uv          # install uv package manager
uv sync --extra tray --extra service  # install dependencies

# Create config
cp video_grouper/config.ini.dist shared_data/config.ini
```

Edit `shared_data/config.ini`:
```ini
[CAMERA.default]
type = dahua                  # or "reolink"
device_ip = 192.168.1.100    # your camera's address (setup's scan finds it)
username = admin
password = your_camera_password

[STORAGE]
path = ./shared_data

[APP]
timezone = America/New_York   # your timezone
```

Run:
```bash
uv run python run.py
```

### Upgrading from 0.5.x (VideoGrouper)

Releases up to 0.5.14 installed the app as **VideoGrouper**. From 1.0.0 it is **Soccer-Cam**,
with a new service name, install folder and data folder, so a 0.5.x install does not upgrade
itself to 1.0.0. Move over by hand:

1. **Turn off automatic updates in 0.5.x.** In `C:\ProgramData\VideoGrouper\config.ini`, set
   `auto_update = false` under `[APP]`, then restart the VideoGrouper service (or reboot).
2. **Uninstall VideoGrouper** from *Settings → Apps*. The uninstaller removes the program and
   its service and leaves `C:\ProgramData\VideoGrouper` and your video folder in place.
3. **Install Soccer-Cam 1.0.0** with `SoccerCamSetup.exe` from the
   [Releases page](https://github.com/mblakley/soccer-cam/releases).
4. **Bring your settings across**, either way:
   - Copy `C:\ProgramData\VideoGrouper\config.ini` to `C:\ProgramData\SoccerCam\config.ini`,
     then restart the Soccer-Cam service (or reboot). Soccer-Cam keeps using the video folder in
     `[STORAGE] path` (by default `C:\ProgramData\VideoGrouper\storage`), and the YouTube,
     Google Drive and Team Tech Tools sign-ins kept inside it. The copied file still says
     `auto_update = false`; set it back to `true` if you want automatic updates.
   - Or run setup again from the dashboard. To keep your videos and sign-ins, enter your old
     storage folder (`[STORAGE] path` in the old `config.ini`) on the Storage step.
5. **Keep `C:\ProgramData\VideoGrouper`** while `[STORAGE] path` points inside it, which is the
   default. To tidy up, stop the Soccer-Cam service, move the storage folder, update
   `[STORAGE] path` to match, start the service and check the dashboard. Only then delete the
   old folder.

### Going back to an older version (Windows)

Uninstall Soccer-Cam from *Settings → Apps*, then run the older `SoccerCamSetup.exe`. Your
settings and videos stay. Installing 0.6.0 or older over a newer version leaves it unable to
update or restart itself.

---

## Step 4: Record a Game

### Recordings Already on the Camera

Soccer-Cam downloads what the camera records from the moment you finish setup, including a
recording that is in progress then. Anything older stays on the camera. To get some of it, open
**Choose which to download** under **Cameras** on the dashboard: it lists each older recording with
its date, length and size, and downloads only the ones you pick. The list appears after Soccer-Cam
has reached the camera. An install that was already downloading from a camera is not affected.

### Try a Test Recording First

After the first setup save, Soccer-Cam opens an illustrated guide to making a short
test recording at home:

1. Turn the camera's power off, then unplug the home-network cable that comes from your
   router. With a PoE injector (the small power box between the router and the camera),
   unplug only the cable from the router and leave the camera's cable in.
2. Wait until **Status** in Soccer-Cam shows the camera as not connected.
3. Turn the camera's power on and let it record for a few minutes.
4. Turn the power off, plug the home-network cable back in, then turn the power on again.
5. Wait until **Status** shows the camera as connected, then watch the test video appear
   and finish processing.

To open the guide again, go to **Setup** and choose **First recording guide**.

### At the Field

1. Set up the tripod at center field, 15-20 feet outside the touchline
2. Extend the tripod to maximum height
3. Power on the battery pack -- the camera starts recording automatically
4. (Optional) If you have a WiFi router, connect your phone to preview and adjust the camera angle. Both near corners of the field should be visible.
5. Enjoy the game!
6. When the game is over, power off the battery pack

### After the Game

1. Take the camera home
2. Connect the camera to your home network with an ethernet cable
3. Power on the camera (plug in the battery or use a wall adapter)
4. Soccer-cam detects the camera automatically and begins downloading

That's it. From here, the pipeline handles everything:

```
Camera detected --> Files downloaded --> Videos combined --> Game trimmed --> Uploaded to YouTube
                    (~20-40 min)        (~5-15 min)        (you respond     (~10-30 min)
                                                            to notification)
```

---

## Step 5: Tell Soccer-Cam Which Game It Was

After a recording is downloaded and joined into one video, Soccer-Cam needs to know who played
and where the game starts. Until then, it shows **Waiting for game details** on the Status page and
stays on your computer. Soccer-Cam won't follow the ball or upload it yet.

### On the Status Page

Soccer-Cam notifies you once when a recording is waiting for details. Click the notification, or open
**Status** and choose **Process this game** beside the recording:

1. Enter your team and the opponent, and choose Home or Away.
2. Enter the kickoff time if you know it, using the time of day (for example, 10:00). The video
   starts one minute before kickoff. Leave it empty to process the whole recording.
3. If you know the field size, choose the kind of field and enter its length or width. You can leave
   this blank. This option only appears when Soccer-Cam makes the video that follows the ball, not
   when AutoCam does.
4. Select **Process this game**.

If the recording has more than one game, like a tournament morning, choose **Add another game**.
Enter the opponent for each game, and set its start and end: drag the slider until the picture
shows the right moment, or type the time of day. Then choose **Process these games**. Each game gets
its own video with its own title, and the time outside the games is left out.

Soccer-Cam keeps what you enter, even if a schedule or phone reply comes in later. For a camera test
with no game, choose **Process as a test** instead.

If several teams share the camera through Team Tech Tools, choose the game under **Choose game**
instead (see Step 6).

### How Big Is the Field?

Soccer-Cam uses the field size to follow the ball and decide how much of the field to show. You don't
have to enter it. Without it, Soccer-Cam assumes a full-size (11v11) field. On a smaller field, the
video may show too much or too little, or lose the ball.

The Status page shows **Assumed full-size field** next to the game. To fix it, choose **Add field
size**:

- Measuring helps most on a small or indoor field, because those differ a lot. Pacing it out is fine.
- If the team plays there again, tick **Use this size for this team's other games at this place**.

Soccer-Cam will then remake the video. It doesn't have to find the ball again, so it's faster than the
first time.

To change the size of a game you already have, open **Status**, then **Advanced**, and choose
**Field size** beside it.

### Did It Find the Right Field?

Soccer-Cam looks for the edge of the field in the video. It can be wrong, for example indoors or
where several fields are side by side, and it can't tell when it is. Before a game is uploaded,
choose **Check the field outline** beside it on the Status page:

- If the line follows the field you played on, choose **Yes, it does**.
- If not, drag the four big dots to the corners of the field, and save. Soccer-Cam then uses your
  outline for this game. It has to find the ball again, which takes about as long as the first time,
  so this is worth doing early.

If Soccer-Cam finds no field at all, the game stops with **Processing failed**. Choose **Show it the
field** beside it and do the same. For a game that is already uploaded, the page is under **Advanced**
on the Status page, as **Field outline**.

### From Your Schedule

**TeamSnap, PlayMetrics or a calendar** fills in your team, the opponent and the location. It
doesn't say where the game starts in the video, so choose **Process this game** to enter the
kickoff time or leave it empty. With phone notifications on, you can answer on your phone instead.
A game that is canceled or has no time yet in TeamSnap or PlayMetrics isn't used.

**Team Tech Tools** doesn't need an answer from you: when phone notifications (NTFY) are off and the
recording overlaps exactly one scheduled game, Soccer-Cam processes the whole recording as that game.

Set up your schedule in **Settings** or in your `config.ini` file.

### On Your Phone (NTFY Notifications)

If you turn on NTFY notifications, Soccer-Cam asks you on your phone where the game starts:
1. You get a notification with a picture from the video.
2. Tap **Yes** if the game has started, or **No** to skip ahead 5 minutes.
3. Once you confirm the start, Soccer-Cam trims and processes the video.

With a Reolink camera, Soccer-Cam first listens for the kickoff whistle and asks only when it
isn't sure.

To set up NTFY:
1. Install the [NTFY app](https://ntfy.sh) on your phone.
2. Subscribe to a unique topic (for example, `my-soccer-team-2026`).
3. Add `[NTFY] enabled = true` and `topic = my-soccer-team-2026` to your `config.ini` file.

---

## Step 6: Watch Your Video

Once the game is trimmed:

- **YouTube** (if enabled): Videos are uploaded automatically. The full-field video goes up first; with ball tracking on, the video that follows the ball is added when processing finishes. Check your YouTube Studio for the new uploads.
- **Team Tech Tools** (if connected): Soccer Cam reports each registered recording's YouTube videos to its team. If Team Tech Tools is temporarily unavailable or you've signed out, Soccer Cam retries the saved report when the connection is back. The existing videos stay on YouTube throughout the retry.
  Open **Settings → TTT → Recording team** to change the team for new recordings. Recordings already registered with Team Tech Tools stay with their original team. Accounts with one managed team can use it automatically.
  If several teams share this installation, select their teams under **Share this camera across teams**. A recording uploads automatically when its footage overlaps one scheduled game across the selected teams. When several games fit, open **Choose game** beside the recording on the Soccer Cam status page. If a schedule is unavailable, the recording stays on the computer while Soccer Cam waits for all selected schedules.
  When NTFY is off and the footage overlaps exactly one scheduled Team Tech Tools game, Soccer Cam keeps the full capture and uses that game. A playlist is optional for this workflow. Footage without a unique scheduled match waits for its details (see Step 5).
  If that game is canceled, postponed, or removed before the videos attach, open **Camera Manager → Recording History** in Team Tech Tools. Open the recording and choose the game to attach any available Tracked and Full field views.
- **Local files**: Combined and trimmed videos are saved in your storage directory, organized by date.

### Tags at the Right Spot

While the camera is recording, ask everyone who tags in Moment Tagger to stand next to it and tap **Sync** once.
Within two seconds, their phone plays a short tune. If Soccer-Cam finds it in the recording, their clips show
the right moment, even when the camera's clock is a few minutes off.

- Everyone can do it, one after another or at the same time. Each phone has its own tune and waits a brief,
  random moment before it plays.
- If someone doesn't tap Sync, or their tune isn't found, Soccer-Cam goes by the other people's tunes. If it
  finds none at all, it goes by the clocks.
- The camera has to record sound. The sound stays on your computer.

### Clips From a Tag File

Someone at the game can tag moments in Moment Tagger and send you the tags as a small file. You don't
need an account, and nothing leaves your computer.

1. On the **Status** page, under Games, choose **Clips from a tag file** and open the file.
2. Check that Soccer-Cam found the right recording.
3. Move the slider to where one of the tags happened. Soccer-Cam finds the others from there.
4. Leave out the tags you don't want, and choose **Make clips**.

Each clip starts 15 seconds before the tag and ends 15 seconds after it. They use the video that
follows the ball if it's ready, otherwise the full-field video. They're saved in the recording's `clips`
folder, named by their time in the video, the tag and the player.

- To find them, right-click the Soccer-Cam icon by the clock, choose **Open video folder**, and open the game's folder, then `clips`.
- Clips that are already there aren't made again. To make one again, delete it from the folder first.
- If Soccer-Cam restarts before you choose **Make clips**, open the file again. After that, it finishes on its own.
- Soccer-Cam can't make clips from a game that isn't trimmed yet or whose videos are in your archive.

---

## What's Running on Your Computer

Soccer-cam has two components that run on your Windows PC:

### The Service (Background Processing)

- Runs silently in the background as a Windows Service
- Starts automatically when your computer boots
- Handles all the heavy lifting: polling the camera, downloading files, combining videos, uploading to YouTube
- You never need to interact with it directly

### The Tray App

- Shows as an icon in your system tray (bottom-right of your screen)
- Right-click to access:
  - **Open Dashboard** or **Configuration** -- see what Soccer-Cam is doing and change settings in your browser
  - **Open video folder** -- see, rename or delete your games in File Explorer
  - **Change video folder...** -- choose where videos are saved
  - **Restart Service** -- restart the background service
  - **Pause Recording** -- pause or resume recording (Reolink cameras only). While it is paused, the tray icon has a red pause sign
  - **Install Update** -- shown when an update is ready to install
  - **Exit** -- close the tray app. The service keeps running, but AutoCam videos wait until you open it again

### How They Work Together

```
Windows Service (background)          Tray App (system tray icon)
   |                                      |
   |-- Polls camera every 60s             |-- Opens the dashboard
   |-- Downloads .dav files               |-- Restarts the service
   |-- Combines into MP4                  |-- Changes the video folder
   |-- Sends NTFY notifications           |-- Pauses recording
   |-- Uploads to YouTube                 |
   |                                      |
   +-------- shared config.ini -----------+
   +-------- shared state.json files -----+
   +-------- shared log files ------------+
```

They communicate through shared files on disk, not through direct connections. Both can run independently.

---

## Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for help with common issues like:
- Camera not found
- Downloads stuck
- Disk full
- YouTube upload failures
- Crash recovery

---

## Next Steps

- **Enable YouTube uploads** -- connect YouTube on the dashboard
- **Enable TeamSnap/PlayMetrics** -- auto-populate game info from your team schedule
- **Enable NTFY notifications** -- get push notifications to identify game start/end times
- **Set up for multiple cameras** -- add `[CAMERA.cam2]` sections to your config
- **Run on Linux** -- use Docker: `docker compose up -d`, then open `http://localhost:8765/setup` on the same computer
