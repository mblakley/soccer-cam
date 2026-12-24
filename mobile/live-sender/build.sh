#!/usr/bin/env bash
# Builds a debuggable test APK with the Android SDK tools alone (no Gradle, no downloads).
# Usage: ANDROID_HOME=<sdk> ./build.sh   ->  build/live-sender-debug.apk
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
tools="$ANDROID_HOME/build-tools/35.0.0"
jar="$ANDROID_HOME/platforms/android-35/android.jar"
bat=""; [ -f "$tools/d8.bat" ] && bat=".bat"
rm -rf build && mkdir -p build/gen build/classes build/dex
"$tools/aapt2" compile --dir res -o build/res.zip
"$tools/aapt2" link --debug-mode -I "$jar" --manifest AndroidManifest.xml --java build/gen -o build/base.apk build/res.zip
javac -nowarn -source 17 -target 17 -XDstringConcat=inline -cp "$jar" -d build/classes \
  $(find src build/gen -name '*.java') 2> >(grep -v -E 'system modules|^1 warning|--release' >&2)
"$tools/d8$bat" --min-api 26 --lib "$jar" --output build/dex $(find build/classes -name '*.class')
(cd build/dex && jar uf ../base.apk classes.dex)
"$tools/zipalign" -f 4 build/base.apk build/live-sender-debug.apk
"$tools/apksigner$bat" sign --ks "$HOME/.android/debug.keystore" --ks-pass pass:android build/live-sender-debug.apk
echo "built build/live-sender-debug.apk"
