# Live sender (experiment)

A small Android app that takes a camera's H.264 stream (RTSP) at the field and sends it on to an RTMP or RTMPS address, such
as YouTube Live. It passes the stream on without re-encoding. It is a test app, not part of a Soccer-Cam release.

- `RtspSource` reads the camera, `RtmpSink` sends, `Relay` joins them. These three are plain Java and also run on a computer.
- Each side reconnects by itself. When the internet falls more than 4 seconds behind, pictures are left out up to the next
  complete one, so the stream stays close to live.
- The camera's recording is not touched: the app only reads a stream and changes no camera setting.
- The camera password and the stream key are typed on the phone and are not saved.

## Limits

- Only H.264 video and AAC sound. A Reolink Duo 3 sends H.264 in its small stream (1536x432). Its full picture (7680x2160) is
  H.265, which this app does not read.
- Sound and picture are lined up by when they arrive, not by the camera's own clock report.

## Build

`ANDROID_HOME=<sdk> ./build.sh` makes `build/live-sender-debug.apk` (needs platform 35, build-tools 35.0.0 and a JDK 17 or later).

A debuggable build also takes its settings over adb (`camera`, `destination` and `loginHelper`, see `MainActivity`). `loginHelper`
is a port on the phone, forwarded with `adb reverse`, where the developer's computer signs the camera's login challenges, so that
the password never reaches the phone. A release build ignores all of these.
