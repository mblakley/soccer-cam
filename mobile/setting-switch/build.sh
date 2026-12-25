#!/usr/bin/env bash
# Builds a debuggable APK with the Android SDK tools alone. Usage: ANDROID_HOME=<sdk> ./build.sh -> build/setting-switch-debug.apk
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
tools="$ANDROID_HOME/build-tools/35.0.0"
jar="$ANDROID_HOME/platforms/android-35/android.jar"
bat=""; [ -f "$tools/d8.bat" ] && bat=".bat"
shared=../live-sender/src/org/soccercam/livesender
rm -rf build/apk && mkdir -p build/apk/gen build/apk/classes build/apk/dex
"$tools/aapt2" compile --dir res -o build/apk/res.zip
"$tools/aapt2" link --debug-mode -I "$jar" --manifest AndroidManifest.xml --java build/apk/gen -o build/apk/base.apk build/apk/res.zip
javac -nowarn -source 17 -target 17 -XDstringConcat=inline -cp "$jar" -d build/apk/classes \
  $(find src build/apk/gen -name '*.java') $shared/Route.java $shared/PhoneRoute.java 2> >(grep -v -E 'system modules|^1 warning|--release' >&2)
"$tools/d8$bat" --min-api 26 --lib "$jar" --output build/apk/dex $(find build/apk/classes -name '*.class')
(cd build/apk/dex && jar uf ../base.apk classes.dex)
"$tools/zipalign" -f 4 build/apk/base.apk build/setting-switch-debug.apk
"$tools/apksigner$bat" sign --ks "$HOME/.android/debug.keystore" --ks-pass pass:android build/setting-switch-debug.apk
echo "built build/setting-switch-debug.apk"
