# Live sender (experiment)

A small Android app that takes a camera's stream (RTSP) at the field and sends it on to an RTMP or RTMPS address, such as
YouTube Live. It either cuts a 1080p view out of the full picture, or passes an H.264 stream on unchanged. It can put the score on
the video. It is a test app, not
part of a Soccer-Cam release.

## The screens

- Before the game, signed in, the game to stream is at the top, picked by its kick-off time; one already streamed from this
  phone is marked. Below it are the Camera and Picture cards, one line each, which open by themselves when something needs
  doing, and Tools (line up the two pictures, test this phone). An Internet card shows only when there is no internet.
- The one button at the bottom names the next step and does it: sign in, find the camera, try a camera that does not answer,
  its password, the Google permission. It says "Go live" only when a tap goes live, and then makes the YouTube
  stream for the game if there is none.
- "Settings" holds signing out, the stream key and watch link, the account's saved cameras, the Internet card and the look.
  It opens during a stream too, and the stream goes on. What would interrupt it, or only count for the next one, is grey there: the
  camera, the stream key, phone data or Wi-Fi, signing out. The router's screen then tells how the router is doing and opens a
  sign-in page, but does not join or leave a Wi-Fi.
- While a stream runs the screen shows the time on air, whether the camera and the internet are all right, the data used, the
  view's controls, the way to the settings, and "Stop streaming", which asks first. "Lock" covers the controls against pocket taps; hold to unlock.
- With a watch link pasted, "Watch" opens it in the YouTube app or the browser and "Share link" sends it. Watching on the
  streaming phone uses extra data.
- "Sun" switches to a bright, high-contrast look, "Dark" back. Colours are those of `docs/UI-DESIGN.md`.

- `RtspSource` reads the camera, `RtmpSink` sends, `Relay` joins them. These are plain Java and also run on a computer.
- `CutOut` opens the picture on the phone's video chip (H.264 or H.265), cuts out the view on the graphics chip and encodes it as
  H.264 at 5 Mbps. `ViewPath` moves the view smoothly and keeps it inside the picture. A person points it with two sliders, or it
  follows the play by itself.
- "Straighten the picture" (on by default) makes the view look like a normal camera's: straight lines stay straight instead of
  bending towards the ends. It is done on the graphics chip in the same step as the cut-out (`Dewarp`), with the model of
  `video_grouper/inference/cylindrical_view.py`: the panorama is 180 degrees wide with equal steps of angle both ways, and the
  view is a full perspective one. It only acts on a picture at least three times as wide as high (Duo 3); others are cut out as
  before. Switch it off if it misbehaves: the picture is then cut out exactly as before, also during a stream.
- "Camera looks down" (20 degrees to start, 0 to 35) depends on how the camera is mounted. If the far touchline slopes when the
  view looks towards an end, move the slider until it is level. It also acts during a stream.
- The middle of the zoom slider is the widest view that is fully straight and fills the screen: about 80 degrees across. A wider one
  would need more sky and grass than the camera's picture has. Towards the ends it zooms in by itself, to about 62 degrees at
  20 degrees of tilt, for the same reason.
- Left of the middle the view goes on widening, up to 176 degrees: the whole field with both goals, also from close behind the
  touchline. Upright lines stay upright, but the touchlines bend a little, less than in the camera's own picture, and black
  bars appear above and below: 12% of the height at 114 degrees, 41% at 176. The bars are straight, and nothing from outside the
  picture shows. The score stays in its corner. On a picture that is not straightened this half of the slider does the same with a
  plain cut-out.
- Points for following the play are tapped on the camera's picture as before.
- Following the play: `Scout` opens the camera's small stream as well and `PlayFinder` finds the most movement on the field in it,
  four times a second and without a model. Meanwhile `HoldBack` keeps the full picture for 5 seconds, still encoded, so the view is
  there when the play arrives. Viewers see everything 5 seconds later. Stop lets
  those last 5 seconds out before it ends; a second tap ends at once, and without internet it ends by itself after 15 seconds. A person marks the field with six taps (`Outline`);
  panning by hand takes the view over. The zoom slider's left half also works while it follows; its right half doesn't, as a close view
  would lose the play. While it follows, the view shows nothing left or right of the marked field, if that is at least one and a half times as wide as the view. On a narrower one only the middle of the view stays on the field, so that it
  always has room to follow. Straightened, the view is narrower than the part of the picture it is cut from (at most 45% of
  the width, not 50%), and it goes on until it really ends with the field. If the small stream fails, the view stays where it is and the live stream goes on.
- The app asks for the field's outline when "Follow the play" is switched on, and again while setting up every new stream with it on:
  the camera may stand somewhere else. Once the camera answers, a new picture appears with the last outline on it, for "Yes, it fits"
  or six new taps. That counts for 10 minutes, and for one stream. It never stops anyone from going live: without an answer the stream
  follows over the whole picture, not with the old outline. Reconnecting keeps the outline, and so does starting the same Team Tech
  Tools stream again after it broke off.
- During a stream the live screen has all of this, and nothing stops for it: the close-up view or the camera's whole picture, straightened
  or not, pan, zoom, following or not, and the field's outline, which the view goes over to smoothly. Two changes are not quite seamless,
  though the connection to YouTube stays. In a stream that began with the whole picture passed on as it is, switching to the close-up
  view makes the phone open the camera's large stream first: viewers see the last picture for a few seconds, and the picture's size
  changes. If the camera doesn't answer, the stream goes back to what it was. From then on the phone makes the pictures, and going back and forth
  shows at once. And switching on "Follow the play" in a stream that began without it holds everything back from then on: nothing new goes
  out for 5 seconds, once, and no picture is lost.
- `PhoneTest` ("Test this phone") runs a generated 7680x2160 clip through the cut-out for 100 minutes and notes speed, delay,
  battery and heat every minute. It needs no camera and sends nothing, so it says nothing about Wi-Fi or mobile internet.
- Internet "Mobile data" is for a field: the phone is on a Wi-Fi that has the camera but no internet.
  `PhoneRoute` ties each connection to its own network. If one is missing, the connection fails and the app says why; with "Mobile data" chosen, it
  never switches to the other one. Before a stream starts, the app tries both sides and shows "NOT STREAMING" with the reason if one
  does not answer. The screen shows about how much mobile data the stream has used. Switch a VPN off first.
- With "Wi-Fi" chosen, and the phone on a Wi-Fi (no VPN), the camera is reached over that Wi-Fi and the stream goes over it too. Mobile
  data is the reserve (`Fallback`): it is used when the Wi-Fi can't connect, or when a connection over it is lost within a minute of
  beginning. The status then says "(mobile data)". It goes back to trying the Wi-Fi after the next lost connection.
- A sign at the top says "LIVE" with the time, in red, only while pictures are really going out, and "Starting", "Reconnecting"
  or "NOT STREAMING" otherwise. The notification says the same.
- Each side reconnects by itself, also when a mobile connection dies without an error: after 6 seconds without one picture getting
  through, the app connects again.
- When the mobile connection gets slow, the cut-out drops straight to what gets through (5, 3, 1.75, 1 or 0.6 Mbps) and tries higher
  again after 10 seconds, later if that fails: a softer picture that keeps moving (`SendRate`). If even that is too much and it
  falls more than 4 seconds behind, pictures are left out up to the next complete one, so the stream stays close to live. Passed on
  unchanged, a stream can only leave pictures out.
- The camera's recording is not touched: the app only reads a stream and changes no camera setting.
- What is typed and ticked is kept on the phone: the camera's address and user name, the switches, choices and sliders, and, encrypted
  with a key in the Android Keystore, the stream key or address and the Team Tech Tools session (`Vault`). The app takes no part in backups. The camera password
  and the router's admin password are not saved: they are asked for once each time the app runs. The field's six marks are kept for
  12 hours, as a start for the next outline.
- Each password and the stream key are hidden, with an eye beside the field that shows what is in it.
- For a Reolink camera its number address is enough, and for YouTube the stream key; other cameras and servers need the full address.

## Limits

- Straightening is a first version: it has been checked by sums and on drawn grids, not yet on a real field. The camera's two
  pictures are taken as one even panorama (no correction for either lens or the join), and the camera is taken to hang level
  from side to side. The 20 degrees is a starting value, not a measured one.
- H.264 or H.265 video and AAC sound. The full picture of a Reolink Duo 3 (7680x2160, H.265) needs a phone whose video chip opens
  it; many stop at 4096 pixels wide, and the app then says so. Its small stream is 1536x432 H.264.
- When the camera's Wi-Fi or the phone is too slow, the picture arrives later and later. From 5 seconds on the app says so, and at
  15 seconds it connects to the camera again, which skips what was still on its way. The app does not switch to the camera's small
  stream by itself.
- A camera may send more than its settings say, for example up to 35 Mbps with a raised limit. A Pixel 5a kept up with a made-up
  4096x1152 clip of 36 Mbps for two minutes. 7680x2160 at that rate, and the same over Wi-Fi, have not been tried.
- When the camera's connection drops while the app follows the play, viewers also miss the 5 seconds that were waiting, and the
  picture stands still until 5 new seconds have come in.
- If the camera is turned during a stream, the outline no longer fits, and the app doesn't notice. Stop, and check the field for the next stream.
- Sound and picture are lined up by when they arrive, not by the camera's own clock report.

- Following was chosen on recorded games and has been tried on a phone only with a made-up game (Pixel 5a, 4096x1152): not yet with a
  real camera, not with 7680x2160, and not for a whole game. It follows movement, not the ball: a long pass or a keeper alone with the
  ball can be outside the view.

While signed in to Team Tech Tools, "Powered by Team Tech Tools" at the bottom of the setup screen opens https://www.teamtechtools.com.

## Sound

"Stream without sound" (on the setup screen and during a stream; off at first, then remembered) sends silence in place of the
camera's sound, for a field where music plays. The camera's own recording keeps its sound.

## The score

While a stream runs, "+1" and "−1" count the goals of both teams. The buttons must be held, so that a brush or a pocket counts nothing.
The score is part of the video, top left, so the replay has it too. It appears with the first goal; "Show the score on the video"
shows or hides it at any time, and the kick-off or a card shows it too. The names come from the Team Tech Tools game, shortened to 16 letters; otherwise they are "Us" and "Them".

- As on television the home team is on the left, on the phone too, and each name has the colour of the team's shirts (`Kit`, 12 to pick
  from). What is behind a name is dark or white, whichever is easier to read. "Colours and sides" sets them during a stream and
  acts at once. Until then both names are white and our team is at home. A new game keeps only our own shirts.
- One button keeps the game's clock: "Kick-off", "Half-time", "2nd half", "Full time". The video shows the minute left of the score, as it
  is counted (the first one is 1'), then HT and FT. Without a kick-off there is no minute. Nobody is asked how long a half is: the second
  one starts from the first one's own time to the nearest five minutes, so 37 minutes count as 35 and the second half starts at 36'.
  Kick-off held late makes every minute late; the clock can't be set.
- A yellow and a red button for each team give a card. It stays below the team's name on the video with its minute, without a player's
  name or number. In the break and after the end it has the last minute of play.
- "Take back" undoes the newest card or press of the clock's button, one at a time. What is undone within 2 seconds never gets on the video.
- The clock goes by the phone's calendar, so it goes on while the stream is stopped, the app is closed or the phone restarts.
- A goal shows on pictures that reached the phone 2 seconds or more after the button was held, however long the video is held back
  (`Score`). So viewers see the goal first. One taken back before it was on the video never gets there.
- The score stays when the stream is started again or the app is closed. A new stream of the same Team Tech Tools game keeps it, another
  game starts at 0-0. With nothing to tell the games apart the app asks, unless nothing was entered or the last entry is over 4 hours old.
- The cut-out draws it in the same step as the view (`Scoreboard`), with Follow the play on or off, straightened or not.
- With the close-up off the camera's stream is passed on unchanged until the score is first shown. From then on the
  phone encodes it again, at its own size and at most 3 Mbps, until the stream ends. If the phone can't, the stream goes on without the score and
  the screen says so.
- Measured on an emulator with a made-up 1536x432 stream of 2 Mbps: 3 Mbps afterwards, a brightness PSNR of about 41 dB against the
  camera's own picture, and about 0.1 seconds of extra delay once settled. The emulator has no video chip and left out some pictures
  while it changed over. Not tried yet: a phone, and YouTube's own handling of the change in the middle of a stream.
- The score stays on the phone: it is not sent to Team Tech Tools.

## Pointing the view

With Follow the play off, the view stays exactly where it was put, also through a lost camera connection, a new stream and
closing the app. Switching it off during a stream holds the picture as it is at that moment and sets the sliders to it.

## Camera passwords

Signed out, the camera password is not saved anywhere: it is asked for once each time the app runs. Signed in to Team Tech
Tools, the password of one of the account's cameras is saved there (encrypted) once the camera has taken it, and filled in from
there; the app says so where it is typed, and "Remove saved password" under the camera takes it away. On the phone it is in
memory only.

It does not matter where the password was typed: in the card's field, in a dialog or at the bottom button. The camera's tick
appears only once the camera has taken it (a login to its video); until then it counts as something to set up. Which of the
account's cameras it is comes from the saved camera that was tapped or the serial number, and for one the account has no serial
number of, its address or name.

With a camera in hand the card shows only that camera; "Switch camera" shows the other ways to one.

## Finding the camera

"Find camera" on the Camera card looks on the Wi-Fi the phone is on, also one without internet (`Finder`, after
`video_grouper/cameras/discovery.py`): every address of that network (of a large one, the 256 around the phone) is knocked on
at port 80 and asked without a password what it is, which tells a Reolink from a Dahua; ONVIF discovery runs beside it and adds
names for cameras that have it on (a new Reolink has it off, and is listed by its make and address). Tapping one asks for its
password, logs in, and shows and remembers the camera's own name. No network address is on the screen: two cameras that look
alike are numbered, and the address, the user name and the list's addresses are under "Type the address", which opens when
asked for or when nothing is found. The password is not kept. When a camera found this way no
longer answers at its address, the app looks again: with the password at hand it knows it by its serial number and changes the
address, otherwise it lists what it found to tap. A typed address (IP or name, with `:port` if needed) is never changed.

A camera with HTTP switched off is not found: type its address. Tried against made-up cameras only, not yet a real one.

## The YouTube stream

Two ways.

**A pasted stream key** (no account needed, "Use a stream key instead"): paste the key from YouTube Studio (studio.youtube.com: Create, Go live). A key does
not tell where to watch, so the game's watch link can be pasted too; "Watch" and "Share link" then appear.

**Team Tech Tools** (for accounts it is switched on for, and a camera manager of a team):

1. "Sign in to Team Tech Tools" opens the browser: Soccer-Cam's own device sign-in.
2. "Sign in with Google" shows Google's own permission sheet (Play services, `AuthorizationClient`, YouTube only). The
   permission stays on the phone; Team Tech Tools never gets a Google token or a stream key.
3. Pick a game or team and tap "Go live". The app itself makes an unlisted broadcast on your channel, not made for
   kids, with "Follow this team on Team Tech Tools: https://www.teamtechtools.com" as its description, that goes live when pictures arrive, and fills in its address without showing it. "Watch" and "Share link" use its link.
4. Once YouTube says it is live, the app tells Team Tech Tools the watch link, the game and when the broadcast began (later, if it can't be reached).
   With a pasted stream key it does the same with the pasted watch link.

Stopping a stream that went live ends it at YouTube (later, if YouTube can't be reached then); one that never got a picture out
is kept for another try until "End this stream", or until the next day. The account's saved cameras are listed in Settings:
tap one to connect to it.

Every YouTube request names your own Google project (`x-goog-user-project`), whose id Team Tech Tools holds for the account
(Soccer-Cam sends it after "Set up my allowance", or it is set on the web), so that it uses your own daily allowance. Without
that id the app makes no YouTube call. The Google account chosen on the phone must be allowed to use the project, and the
project needs the YouTube Data API. Google knows the app by its package name and signing key (an Android OAuth client).

- `Ttt` and `YouTube` hold the calls (plain Java), `Callback` takes the browser back on this phone only, `GoogleAccess` asks for
  the permission, `TttPhone` keeps things, `TttPanel` is the part at the top of the screen. The Team Tech Tools session is encrypted with a key in
  the Android Keystore. The stream's address, which holds the key, is kept in memory only and asked from YouTube again after a
  restart.
- The service's address is `https://api.teamtechtools.com`. A debuggable build takes another one over adb (`--es ttt <https
  address of the API>`, empty for the usual one). It has to be the API's own address: a web front that asks for a passphrase
  answers the app with its passphrase page. `--ez google true` shows Google's permission sheet by itself.

## Using the place's Wi-Fi

For a GL.iNet travel router with software 4.x (written for the GL-SFT1200), with the phone and the camera on the router. The
router joins the Wi-Fi of the place ("repeater") and shares it, so that the stream can go over it instead of mobile data.

1. Stop the stream, switch a VPN off, and have the phone on the router's Wi-Fi.
2. Tap "Use this place's Wi-Fi", type the router's admin password and log in.
3. Tap the Wi-Fi of the place, type its password if it has one, and tap Join. The router's own Wi-Fi may drop while it does. If
   the phone moves to another Wi-Fi, the app says which one to join again, and carries on by itself when it is back.
4. When it says "Done", tap "Stream over this Wi-Fi", which switches Internet to Wi-Fi. "Disconnect the router from this Wi-Fi"
   undoes it.

If the place wants a sign-in on a web page first, the app says so and shows "Sign in to this Wi-Fi". The page opens in the app, closes
by itself once there is internet, and the app says "It worked".

- A browser on the phone doesn't get to that page: the router's Wi-Fi has no internet yet, so the phone asks over mobile data. The
  app's page (`PortalActivity`) goes over the router's Wi-Fi only. To the place, the router is the one that signs in, and everything
  behind it is online afterwards.
- The page is asked for with plain http, which a place can answer with its own page, at the address the router found, then at a few known
  ones, the last without a name. For this the app allows plain http (`res/xml/network.xml`).
- Meanwhile the router is in its own login mode, if its software has one. It then uses the place's name service, lets names lead to
  private addresses, and pauses a VPN and filters. The app ends that mode afterwards, unless the internet only works in it.
- There is internet when a plain test page and a secure one both answer: some places let the plain one through to everybody.
- Not covered: older router software without a login mode, if "DNS Rebinding Attack Protection" or a name service of its own is on (switch
  those off in the router's web page), a place that wants a sign-in with Google or Facebook, as those refuse pages inside
  apps, and one that ends the sign-in after some hours: then sign in again.
- The phone's Private DNS with a fixed name blocks such pages. The app says so and where to change it.
- Tried with a made-up router and sign-in page only, not yet at a real place.
- `Router` talks to the router at the Wi-Fi's gateway address, `http://<gateway>/rpc`, and changes nothing but which Wi-Fi the
  router uses, and that login mode. The router stays the camera's router, so the camera goes on recording as before. It refuses to join in any other
  mode than router mode.
- Not possible: a Wi-Fi with a user name, a hidden one,
  and one whose addresses are the same as the router's (192.168.8.x): the app has the router leave it again.
- An app cannot keep a phone on a Wi-Fi without internet. Switching off Auto-connect for other networks at the field helps.
- The router remembers a Wi-Fi it joined, with its password, and may join it again by itself. Disconnecting stops that until the
  next join; to forget the network altogether, use the router's web page.
- Written from the router's software (4.8) and tried once on a real router: joining worked.

## Lining up the camera's two pictures

A camera with two lenses, such as the Reolink Duo 3, puts two pictures side by side. "Line up the camera's two pictures" shows the
strip where they meet, with a fresh picture about every second. The halves are moved by the app itself, by dragging the right half
with one finger, or with buttons. It needs the camera's Wi-Fi, no internet. It reads and writes the
camera's own setting for this (`GetStitch`, `SetStitch`: distance, sideways, up/down) and nothing else. The camera keeps the values
when it is switched off. "Back to before" restores what it had when the first change was made, also after the app was closed;
"Factory" restores what it came with.

- "Line up by itself" pushes the halves apart for a moment, so that the strip where they meet is in the picture twice, measures how
  far apart the two are, checks that at a second setting, and sets the values that fit. If the pictures don't say it clearly, it
  says so and puts back what the camera had, also after a lost connection or when the app was closed in the middle. The recording
  shows the jumps, so do it before the game.
- Tried with a real Duo 3 on December 25, 2026, through a window with an insect screen, run on a computer: from three different
  starting values it ended at up/down 14 or 15 and sideways 8 to 10, four times out of four, and the lawn ran straight across the seam. Not tried yet: on a field, and from a
  phone. Always look at the result before the game.
- Sideways is measured at about a third of the picture's height, where most of the play is. Things right in front of the camera
  stay shifted.
- "Keep" (or "Looks good") adds the time and the values to `lined-up.txt` in the app's own files.
- One setting fits one distance: line up at the distance where most of the game happens.
- Measured on a Duo 3: one step of up/down moves the halves about 2.5 rows against each other (the right one goes up), one step of
  "sideways +" brings them about 1.7 columns closer together. A change is confirmed after about a quarter of a second.
- What the screen shows as set is what the camera answered, never what was tapped. A change that got lost is not repeated by itself.
- Tried with a real Duo 3 indoors on December 25, 2026, with the phone's calls passed on by a computer: a step of 34 to 40 rows
  became 0 to 4 at every depth in the room with 16 steps up, and "Back to before" restored the old values. Not tried yet: a phone
  that talks to the camera directly, and a whole field.

## Build

`ANDROID_HOME=<sdk> ./build.sh` makes `build/live-sender-debug.apk` (needs platform 35, build-tools 35.0.0, a JDK 17 or later, and
ffmpeg for the test clip). The libraries for Google's permission sheet, and R8, are fetched once into `libs/` as `libraries.txt`
names and checksums them. `CLIP=4096x1152 ./build.sh` makes a build for trying the phone test on phones that stop at 4096,
and `RATE=35` a clip of about that many Mbps instead of 20.

`./test.sh` checks the parts that need no phone.

`python test/phone_check.py` tries the app on a phone against a made-up camera with a real Duo 3's habits: a small stream that never says its
pictures come in order, and now and then two pictures with the same time. A Pixel 5a stopped following the play because of the first and
lost pictures because of the second, and clips made by an encoder show neither. Run it after every change to how the app reads or opens video.

A debuggable build also takes its settings over adb (`camera`, `destination`, `loginHelper` and more, see `MainActivity`). `loginHelper`
is a port on the phone, forwarded with `adb reverse`, where the developer's computer signs the camera's login challenges, so that
the password never reaches the phone. A release build ignores all of these.
