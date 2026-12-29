#!/usr/bin/env bash
# Checks the parts that need no phone. Needs a JDK 17 or later and ffmpeg.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/samples build/check
sample() { # name size codec options...
  [ -s "build/samples/$1" ] || ffmpeg -v error -y -f lavfi -i "testsrc2=s=$2:r=20:d=1" -pix_fmt yuv420p -c:v "$3" -preset ultrafast "${@:4}" "build/samples/$1"
}
sample 7680x2160.h265 7680x2160 libx265 -x265-params log-level=error
sample 4096x1152.h265 4096x1152 libx265 -x265-params log-level=error:keyint=10:bframes=0
sample 1536x432.h264 1536x432 libx264
sample 1920x1080.h264 1920x1080 libx264
javac -Xlint:all -d build/check $(grep -L 'import android' src/org/soccercam/livesender/*.java) test/org/soccercam/livesender/*.java
java -cp build/check org.soccercam.livesender.Checks build/samples
