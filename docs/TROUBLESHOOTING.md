# Troubleshooting Guide

A practical guide for resolving common issues with the soccer-cam automated video recording pipeline.


## Camera Not Found

If the app reports that it cannot connect to the camera:

- **Is the camera powered on?** Check that the power indicator light is solid (not blinking or off).
- **Is the Ethernet cable connected?** Make sure the cable is firmly seated at both the camera and the router/switch. Try unplugging and re-plugging.
- **Did its address change?** If your router gave the camera a new address, soccer-cam looks for it on your home network and moves to it by itself, within about an hour. To do it now, open the dashboard, choose **Add a camera**, click **Scan for cameras** and pick it: setup recognises it and updates it rather than adding another.
- **On a Mac, may Soccer-Cam use your network?** Open **System Settings → Privacy & Security → Local Network** and check that Soccer-Cam is turned on.
- The app polls the camera every 60 seconds and logs each connection attempt. If the camera is temporarily unreachable, it will reconnect automatically once the issue is resolved.
- Connection history is tracked in `camera_state.json`, which can help pinpoint when connectivity was lost.
- **If using a WiFi router at the field:** to preview the camera there, your phone must be on that router's WiFi. Nothing needs to change for home: back on your home network, soccer-cam finds the camera again.


## Downloads Stuck or Failing

The pipeline is designed to handle download failures gracefully:

- **Automatic retries:** Failed downloads are retried up to 3 times before being marked as failed.
- **Crash recovery:** If the app was interrupted mid-download, it recovers on restart. The StateAuditor scans all directories and re-queues any incomplete downloads automatically.
- **Check the logs** for messages containing "DOWNLOAD: An error occurred" to understand the specific failure.
- **WiFi or network drops:** Downloads resume from scratch per-file (partial files are cleaned up automatically). This means a dropped connection wastes the progress on the current file, but does not corrupt anything.
- **If a file repeatedly fails:** Check the camera's storage for signs of corruption. Try power-cycling the camera and re-running the app. In rare cases, a file on the camera's SD card may be unreadable.
- **If a file can never be downloaded** (unreadable on the SD card, say): open the dashboard's **Downloads that keep failing** section. It lists every file that has failed its retries, with how many rounds it has failed and the last error. Until a file like that downloads, it holds back its camera's progress marker, so later games are not archived. Click **Skip**, check the details, and **Confirm skip** to give up on it: it is never downloaded, the rest of its game is processed without it, and later games move on. This cannot be undone from the dashboard, so try power-cycling the camera first.


## Disk Full

The app monitors available disk space to prevent running out of storage mid-download:

- Before each download, the app checks that at least 2 GB of free space is available (by default).
- You can adjust this threshold in `config.ini`:
  ```ini
  [STORAGE]
  min_free_gb = 2
  ```
- Each game recording is typically 5-15 GB depending on duration and camera resolution.
- **To free up space:**
  - Delete old games that have already been uploaded: right-click the Soccer-Cam icon by the clock, choose **Open video folder** and delete the game's folder. Other Windows users than the one who installed Soccer-Cam need an administrator for this.
  - Don't delete or rename a game while Soccer-Cam is working on it. One that is still downloading starts over from the camera.
  - Empty your recycle bin (deleted files still consume disk space until the bin is emptied).
  - Move completed recordings to an external drive.
  - Increase the `min_free_gb` threshold if you want a larger safety margin.
- Highlight reel cuts (`<storage>/highlights/<reel id>/`) are kept for 30 days after Team Tech
  Tools has the finished reel, then deleted when the app starts. The reel stays on YouTube. Change
  the number of days with `highlight_cut_retention_days` under `[STORAGE]`.


## Clip Requests or Highlight Reels Not Being Picked Up

- Team Tech Tools has a per-team **remote processing** setting (on by default). A team admin can turn it off.
- While it is off for a team, that team's pending clip requests, highlight reels and reprocess requests stay queued and this app does not start them. Work this app has already started still finishes.
- If a lookup of the setting fails, or Team Tech Tools does not report it, nothing is held back.
- To resume: ask a team admin to turn remote processing back on in the team's Development page.

## YouTube Upload Fails

Several things can cause upload failures:

- **Quota exceeded:** YouTube refuses further uploads once you hit its limit. The app detects this, holds the upload, and re-probes every 30 minutes (`quota_retry_minutes`) until the limit frees. It deliberately does not wait for a fixed reset time: the limit that usually bites is an account-level one that rolls off on its own schedule -- measured at 75-90 minutes in one test, and observed still rejecting 3h39m after midnight Pacific in another. No action is needed on your part.
- **Token expired:** If your YouTube authentication has expired, connect YouTube again on the dashboard. The app sends an NTFY notification when this happens so you know to take action.
- **A permission is missing after Google's page:** Google leaves every permission box empty. Soccer-Cam names the one it needs; click **Try again**, check every box, then **Continue**.
- **"No Google Cloud quota project is set up":** You connected YouTube but the quota step didn't finish. Open the dashboard's YouTube section and click **Set up YouTube quota**. Uploads stay paused until it's done -- on purpose, so they never draw on a shared allowance.
- **"This Google account has no YouTube channel yet":** The account you picked can't receive uploads until it has a channel. Create one at youtube.com/create_channel; nothing else needs redoing.
- **"Soccer-cam's Google sign-in app is missing a setting":** A problem on the app's side, not yours. Report it.
- **Missing credentials (own Google Cloud client only):** If you use your own OAuth client instead of Connect YouTube, make sure `client_secret.json` is present in your `youtube/` directory.
- **Upload interrupted:** If an upload is cut short (network drop, app restart, etc.), the file will be retried up to 3 times automatically.

### Uploaded, but not published yet

An upload finishing is not the same as the video playing. After the upload,
soccer-cam asks YouTube whether each video plays, and only then marks the game
`complete` and reports it to Team Tech Tools.

- **YouTube is still processing it:** normal for a long game. The dashboard shows
  the group's error text "still processing", and Team Tech Tools shows the upload
  step as running. soccer-cam asks YouTube again every 5 minutes for the first
  hour, then every 30 minutes, and publishes the game as soon as it plays. Nothing
  is uploaded twice. After 24 hours of processing the game is flagged as below.
- **YouTube blocked it (`upload_blocked`):** usually a Content ID claim on music
  heard in the video, or another rejection. The group's status becomes
  `upload_blocked` with the reason, Team Tech Tools shows the upload step as failed
  with the same reason, and you get one NTFY notification. A video that does play
  (often the full-field one) is still published; the blocked one is not. If you
  get the claim released in YouTube Studio, soccer-cam notices within 6 hours and
  publishes the game by itself.
- **YouTube blocked it after it was published:** a claim can arrive hours or
  days later. soccer-cam checks each published video every 6 hours for 7 days
  (the list is `youtube_published_watch.json` in the storage folder, so archiving
  the group doesn't stop it). A video YouTube now blocks is marked unavailable in
  Team Tech Tools, whose game page then says "Video unavailable (blocked by
  YouTube)" instead of showing the player, and you get one NTFY notification
  (both are retried at the next check if they fail). A blocked video keeps
  being checked until it plays again; when the claim is released, soccer-cam tells
  Team Tech Tools it plays again and the game page shows the player again.

### Ball tracking is taking a long time

Finding the ball is the slow part. Soccer-Cam uses the PC's graphics chip, also
one built into the processor. A 90-minute game took 7.6 hours on the one laptop
we timed (Core i7-1270P with Iris Xe graphics), without making the video. On a PC
without graphics it can use, it runs on the processor: about 35 hours for that
game on the same laptop, estimated from a 15-second clip. Other PCs can be slower
or faster.

That is the fast search, for recordings at least 7680 pixels wide. For others,
and when it cannot be used, Soccer-Cam searches the whole field with the larger
model, which takes several times as long. The log says which one runs, after
"detect: searching the". To always search the whole field, set
`fast_search = false` under `[PIPELINE.ball_detect]` in `config.ini`.

While it runs, Status shows how much is done under the recording's steps
and, after the first minutes, about how long is left, from the speed of the last
minutes. That covers finding the ball only; making the video comes after it. The full-field
video uploads without waiting. If the computer or the service restarts, the
percentage starts again; the fast search reads the video twice and does not
repeat a first reading that was finished.

### Processing failed, but the full-field video uploaded

When a processing step fails (field detection, ball detection or the render),
or the recording is stored upside down or shows no field Soccer-Cam can find, the
recording keeps the status `pipeline_failed` and Status shows the step that
failed with its error. The full-field video is already on YouTube, or still
uploads with your usual settings, and is published on its own; the ball-following (Tracked) view
is not uploaded, because a failed run can leave a partial render behind. The
recording's source stays on disk, so you can fix the cause and use **Restart
from** the failed step. When the retry finishes, only the Tracked video uploads,
it is added beside the full-field one, and the recording completes.

If Status says no full-field video (a `-raw.mp4` file) was found, or that it
could not be read, restart the recording from **Trim** to rebuild it.

For Homegrown source installations using a self-contained box-query ONNX file, set
`resume_box_query = True` under `[PIPELINE.ball_detect]` to retain completed
blocks of raw ball detections. A retry on the same host can reuse those
blocks while decoding the original video and rebuilding person observations,
Near detections and stabilization. A fresh stabilization reprocess request,
a changed source or model, or an incompatible runtime gets a fresh checkpoint.
CUDA checkpointing requires a single identifiable NVIDIA GPU.
If the provider or decoded clock changes after replay starts, SoccerCam
retries the pass with fresh inference.

## Video Processing Seems Slow

Video processing involves two main steps, both of which are generally fast:

- **Combining videos:** This stream-copies the audio and video tracks (no re-encoding), so it usually takes just a few minutes per hour of footage.
- **Trimming:** Also uses stream-copy, making it very fast -- typically just seconds.
- The processing timeout scales with file size (30 seconds per MB, with a minimum of 30 minutes), so very large files will not be prematurely terminated.
- Check the logs for "Combine" or "Trim" progress messages to confirm processing is actually running.
- **Very large files** (2+ hours of 4K panoramic video): processing can take 10-30 minutes. This is normal.
- If processing appears completely stalled, check that FFmpeg is installed and accessible. The app requires FFmpeg for all video operations.


## NTFY Notifications Not Arriving

The app uses NTFY to send push notifications for game start/end confirmation and status updates:

- **Is the NTFY app installed?** Install it from your phone's app store if you have not already.
- **Are you subscribed to the correct topic?** The topic name must match exactly between your `config.ini` (under `[NTFY]`) and the NTFY app on your phone. Topic names are case-sensitive.
- The app waits indefinitely for your responses -- there is no timeout, so take your time.
- **If you responded but nothing happened:** Check the app logs for "NTFY: Response received" messages. If the response was received but not acted on, there may be a downstream issue.
- **Self-hosted NTFY server:** Verify that the server URL in `config.ini` is correct and that the server is accessible from both your phone and the machine running the app.


## Application Won't Start

Common startup issues and their fixes:

- **"Configuration file not found":** Create `config.ini` by copying the `config.ini.dist` template and filling in your values.
- **"Access denied" opening `config.ini` on Windows:** It holds your camera's password, so only the Windows user who installed Soccer-Cam and administrators can open it. Change settings in the dashboard instead, or open the file as an administrator. To make another Windows user the owner, sign in as them and run the installer again.
- **Check `config.ini` for common mistakes:**
  - Timezone must use an underscore, not a space: `America/New_York` (not `America/New York`).
  - The storage path must point to a directory that either exists or can be created by the app.
  - The camera IP must be a valid, reachable address.
- The app validates the storage path on startup and logs a clear error if it cannot write to the configured location.
- **"Soccer-Cam can't save in ..." on Windows:** click the Soccer-Cam icon by the clock, choose **Change video folder...** and pick another drive or folder. If the drive isn't plugged in, plug it in; Soccer-Cam goes on by itself. The service runs under a Windows account of its own: it can use folders it makes on your drives or in your Videos folder, not other people's folders. Network folders can't be used; choose a drive in or plugged into the computer.
- If the app closes immediately with no visible error, try running it from a terminal (`uv run python run.py`) to see the full error output.


## Crash Recovery / Power Outage

The pipeline is designed to recover from unexpected shutdowns automatically:

- **State persistence:** Each video group's processing state is saved to a `state.json` file in its directory. This means the app always knows where it left off.
- **On restart, the StateAuditor scans all directories** and re-queues any interrupted work:
  - Downloads in "pending", "downloading", or "download_failed" state are re-queued for download. Files you skipped from the dashboard are not.
  - Directories where all files have been downloaded but not yet combined are sent to the combine step.
  - Combined videos that are still awaiting match info are re-processed through the remaining steps.
- **Queue state is persisted to disk** between restarts, including queued items and retry counts. This means the app picks up right where it left off without losing track of retry attempts.
- In most cases, simply restarting the app after a crash or power outage is all that is needed. The pipeline will resume processing within 60 seconds.


## Videos From Wrong Time / Home Recordings

If the app is processing recordings that were made at home rather than at the field:

- The app uses "connected timeframes" to determine which recordings to process. It filters based on when the camera was connected and available.
- **If the camera is always connected to your home network**, all recordings from the camera will be processed, including those made at home. This is the most common cause of unwanted recordings.
- **Recommended workflow to avoid this:**
  1. Bring the camera to the game and record as usual.
  2. When you return home, plug the camera into your network.
  3. Let the app download and process the game recordings.
  4. Once downloads are complete, unplug the camera until the next game.
- The app can send an NTFY notification when downloads are complete, letting you know it is safe to disconnect the camera.
- This approach ensures only field recordings are captured during the "connected" window.
