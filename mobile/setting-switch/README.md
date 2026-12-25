# Setting switch

A small Android test app that changes picture settings of a Reolink camera during a recording, to compare them on real play. It is a
measuring tool, not part of the live sender. The occasion is chosen at the start:

- **Outdoor day:** two buttons, sharpening 128 ("Changed") and 145 ("Normal").
- **Game:** four profiles of exposure (Auto or Anti-Smearing) and noise reduction (on or off). "Next" goes through them: A B D C in the
  first half, C D B A in the second, a press every 7:30 after the kick-off button, with an alarm. Before that a warm-up through all four;
  one that looks wrong can be left out, and its blocks stay on A. "Normal" always goes back to A.

- It reads the camera's picture, exposure, encoder and recording settings before and after a press, and says "DONE" only when the new
  value was read back and everything else is the same. Otherwise it says "NOT changed", "NOT restored" or "NOT KNOWN YET", in red.
- About a minute after each press it looks for a recorded file that ended after the press, and says whether the camera is still recording.
- "Show a picture" fetches one small picture. It is shown and kept nowhere.
- The camera reports its limits for shutter and gain, not the values it uses for a picture. The limits are in the list of presses.
- It can write the picture and the exposure settings only. If the camera can't be reached, it sends nothing.
- It talks to the camera only over the phone's Wi-Fi, never over mobile data.
- The password is kept in memory until the app is closed. It is in no file, log or address.
- Every press is written down with the phone's time, the time the change was sent and answered, and how far the camera's clock is off.
- It gives every login back, because the camera allows five at a time and needs one itself.

`ANDROID_HOME=<sdk> ./build.sh` builds it. `./test.sh` plays every fault against a made-up camera on this computer.
