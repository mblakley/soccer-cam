#!/usr/bin/env bash
# Builds a debuggable test APK with the Android SDK tools alone (no Gradle, no downloads).
# Usage: ANDROID_HOME=<sdk> ./build.sh   ->  build/live-sender-debug.apk
# The phone test needs a clip: ffmpeg makes it once, in clips/. CLIP=4096x1152 makes a build for phones that stop at 4096,
# RATE=35 one with a clip at 35 Mbit/s instead of 20.
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
tools="$ANDROID_HOME/build-tools/35.0.0"
jar="$ANDROID_HOME/platforms/android-35/android.jar"
bat=""; [ -f "$tools/d8.bat" ] && bat=".bat"
rate="${RATE:-20}"
clip="clips/${CLIP:-7680x2160}$([ "$rate" = 20 ] || echo "-$rate").h265"
if [ ! -s "$clip" ]; then
  mkdir -p clips
  ffmpeg -v error -y -f lavfi -i "testsrc2=s=${CLIP:-7680x2160}:r=20:d=4" -vf noise=alls=$((rate * 3 / 5)):allf=t -pix_fmt yuv420p -c:v libx265 \
    -preset superfast -b:v ${rate}M -maxrate ${rate}M -bufsize ${rate}M -bsf:v hevc_metadata=level=5 \
    -x265-params log-level=error:keyint=40:min-keyint=40:scenecut=0:bframes=0:slices=1 "$clip.part.h265"
  mv "$clip.part.h265" "$clip"
fi
rm -rf build && mkdir -p build/assets build/gen build/classes build/dex
"$tools/aapt2" compile --dir res -o build/res.zip
cp "$clip" build/assets/camera.h265
"$tools/aapt2" link --debug-mode -A build/assets -I "$jar" --manifest AndroidManifest.xml --java build/gen -o build/base.apk build/res.zip
javac -nowarn -source 17 -target 17 -XDstringConcat=inline -cp "$jar" -d build/classes \
  $(find src build/gen -name '*.java') 2> >(grep -v -E 'system modules|^1 warning|--release' >&2)
"$tools/d8$bat" --min-api 26 --lib "$jar" --output build/dex $(find build/classes -name '*.class')
(cd build/dex && jar uf ../base.apk classes.dex)
"$tools/zipalign" -f 4 build/base.apk build/live-sender-debug.apk
key="$HOME/.android/debug.keystore"
if [ ! -f "$key" ]; then
  mkdir -p "$HOME/.android"
  keytool -genkeypair -keystore "$key" -storepass android -keypass android -alias androiddebugkey -dname "CN=Android Debug" \
    -keyalg RSA -keysize 2048 -validity 10000
fi
"$tools/apksigner$bat" sign --ks "$key" --ks-pass pass:android build/live-sender-debug.apk
echo "built build/live-sender-debug.apk"
