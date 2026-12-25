# Setting switch

A small Android test app with two buttons that change one picture setting of a Reolink camera during a recording: sharpening 128
("Changed") and 145 ("Normal"). It is a measuring tool, not part of the live sender.

- It reads the camera's picture, exposure, encoder and recording settings before and after a press, and says "DONE" only when the new
  value was read back and everything else is the same. Otherwise it says "NOT changed", "NOT restored" or "NOT KNOWN YET", in red.
- It can write the picture settings only. If the camera can't be reached, it sends nothing.
- It talks to the camera only over the phone's Wi-Fi, never over mobile data.
- The password is kept in memory until the app is closed. It is in no file, log or address.
- Every press is written down with the phone's time, the time the change was sent and answered, and how far the camera's clock is off.
- It gives every login back, because the camera allows five at a time and needs one itself.

`ANDROID_HOME=<sdk> ./build.sh` builds it. `./test.sh` plays every fault against a made-up camera on this computer.
