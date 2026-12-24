# Live sender (experiment)

A small Android app that takes a camera's stream (RTSP) at the field and sends it on to an RTMP or RTMPS address, such as
YouTube Live. It either cuts a 1080p view out of the full picture, or passes an H.264 stream on unchanged. It is a test app, not
part of a Soccer-Cam release.

- `RtspSource` reads the camera, `RtmpSink` sends, `Relay` joins them. These are plain Java and also run on a computer.
- `CutOut` opens the picture on the phone's video chip (H.264 or H.265), cuts out the view on the graphics chip and encodes it as
  H.264 at 5 Mbps. `ViewPath` moves the view smoothly and keeps it inside the picture. For now a person points it with two sliders.
- `PhoneTest` ("Test this phone") runs a generated 7680x2160 clip through the cut-out for 100 minutes and notes speed, delay,
  battery and heat every minute. It needs no camera and sends nothing, so it says nothing about Wi-Fi or mobile internet.
- "Camera over Wi-Fi, stream over mobile data" is for a field: the phone is on a Wi-Fi that has the camera but no internet.
  `PhoneRoute` ties each connection to its own network. If one is missing, the connection fails and the app says why; it never
  switches to the other one. Before a stream starts, the app tries both sides and shows "NOT STREAMING" with the reason if one
  does not answer. The screen shows about how much mobile data the stream has used. Switch a VPN off first.
- Each side reconnects by itself, also when a mobile connection dies without an error: after 6 seconds without one picture getting
  through, the app connects again. When the internet falls more than 4 seconds behind, pictures are left out up to the next
  complete one, so the stream stays close to live.
- The camera's recording is not touched: the app only reads a stream and changes no camera setting.
- The camera password and the stream key are typed on the phone and are not saved. For a Reolink camera its number address is
  enough, and for YouTube the stream key; other cameras and servers need the full address.

## Limits

- H.264 or H.265 video and AAC sound. The full picture of a Reolink Duo 3 (7680x2160, H.265) needs a phone whose video chip opens
  it; many stop at 4096 pixels wide, and the app then says so. Its small stream is 1536x432 H.264.
- Sound and picture are lined up by when they arrive, not by the camera's own clock report.

## Build

`ANDROID_HOME=<sdk> ./build.sh` makes `build/live-sender-debug.apk` (needs platform 35, build-tools 35.0.0, a JDK 17 or later, and
ffmpeg for the test clip). `CLIP=4096x1152 ./build.sh` makes a build for trying the phone test on phones that stop at 4096.

`./test.sh` checks the parts that need no phone.

A debuggable build also takes its settings over adb (`camera`, `destination`, `loginHelper` and more, see `MainActivity`). `loginHelper`
is a port on the phone, forwarded with `adb reverse`, where the developer's computer signs the camera's login challenges, so that
the password never reaches the phone. A release build ignores all of these.
