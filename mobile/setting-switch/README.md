# Setting switch

A small Android test app that changes picture settings of a Reolink camera during a recording, to compare them on real play. It is a
measuring tool, not part of the live sender. The occasion is chosen at the start:

- **Outdoor day:** sharpening 145 (normal) and 128, in blocks of 3 minutes: 145 128 128 145 145 128 128 145.
- **Game:** four profiles of exposure (Auto or Anti-Smearing) and noise reduction (on or off), A B D C in the first half and C D B A in the
  second. The length of a half is chosen before; a block is a quarter of it.

"Start" is the only tap outdoors. In a game there is a second one, "Second half": the phone buzzes when the first half is
over and again two minutes later, and after another minute the app starts the second half by itself. A late tap still counts. From then on the app compares what the clock wants (`Plan`) with what the camera last said and sends a change
when they differ, also with the screen off. The order starts again until "Stop", and ends by itself on normal: after the second half, or after two rounds. When the
camera can't be reached it tries again every 15 seconds, and rings after a minute. "Try all four", before a game, sets each profile once
for 15 seconds and shows a picture of it; one that looks wrong can be left out, and its blocks stay on A.

- It reads the camera's picture, exposure, encoder and recording settings before and after a press, and says "DONE" only when the new
  value was read back and everything else is the same. Otherwise it says "NOT changed", "NOT restored" or "NOT KNOWN YET", in red.
- About a minute after a change it looks for a recorded file that ended after it. If there is none a minute later either, it stops,
  goes back to normal and rings.
- Pictures are shown and kept nowhere.
- Each reading also puts one line "Settings" with every setting into the list, with the phone's time: picture, exposure, encoding,
  recording, and how the two pictures are lined up (`Stitch`, only read, never changed). "Share the times" sends the whole list; the screen leaves these lines out.
- The camera reports its limits for shutter and gain, not the values it uses for a picture. The limits are in the list of presses.
- It can write the picture and the exposure settings only. If the camera can't be reached, it sends nothing.
- It talks to the camera only over the phone's Wi-Fi, never over mobile data.
- The password is kept in memory until the app is closed. It is in no file, log or address.
- Every press is written down with the phone's time, the time the change was sent and answered, and how far the camera's clock is off.
- It gives every login back, because the camera allows five at a time and needs one itself.

`ANDROID_HOME=<sdk> ./build.sh` builds it. `./test.sh` plays every fault against a made-up camera on this computer.
