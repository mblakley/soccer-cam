#!/usr/bin/env bash
# Every fault a press can meet, against a made-up camera on this computer. Needs a JDK 17 or later.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/check
javac -Xlint:all -d build/check $(grep -L 'import android' src/org/soccercam/settingswitch/*.java) \
  ../live-sender/src/org/soccercam/livesender/Route.java test/org/soccercam/settingswitch/*.java
java -cp build/check org.soccercam.settingswitch.Checks "$(mktemp -d)"
