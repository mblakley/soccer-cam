#!/usr/bin/env bash
# Builds a debuggable test APK with the Android SDK tools alone (no Gradle). The libraries for Google's sign-in are fetched
# once into libs/, as libraries.txt names them and only if their checksums match; R8 drops what the app doesn't use.
# Usage: ANDROID_HOME=<sdk> ./build.sh   ->  build/live-sender-debug.apk
# The phone test needs a clip: ffmpeg makes it once, in clips/. CLIP=4096x1152 makes a build for phones that stop at 4096,
# RATE=35 one with a clip at 35 Mbit/s instead of 20.
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
# Git Bash's /c/... paths mean nothing inside a Java class path.
if command -v cygpath > /dev/null; then ANDROID_HOME=$(cygpath -m "$ANDROID_HOME"); fi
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
mkdir -p libs
grep -v '^#' libraries.txt | tr -d '\r' | while read -r sum url; do
  file="libs/${url##*/}"
  if [ ! -s "$file" ]; then
    curl -sSfL -o "$file.part" "$url"
    mv "$file.part" "$file"
  fi
  echo "$sum *$file" | sha256sum -c --quiet - || { echo "wrong checksum: $file (delete it and build again)" >&2; exit 1; }
done
rm -rf build && mkdir -p build/assets build/gen build/classes build/dex build/lib
# An .aar holds its classes, resources and keep rules.
jars=(); res=(); rules=(); packages=""
while read -r sum url; do
  name="${url##*/}"
  case "$name" in
    r8-*) r8="libs/$name" ;;
    *.jar) jars+=("libs/$name") ;;
    *.aar)
      out="build/lib/${name%.aar}"
      mkdir -p "$out"
      unzip -q -o "libs/$name" -d "$out"
      [ -f "$out/classes.jar" ] && jars+=("$out/classes.jar")
      if [ -f "$out/proguard.txt" ]; then rules+=(--pg-conf "$out/proguard.txt"); fi
      package=$(sed -n 's/.*package="\([^"]*\)".*/\1/p' "$out/AndroidManifest.xml" | head -1)
      if [ -d "$out/res" ] && [ -n "$(find "$out/res" -type f)" ]; then
        "$tools/aapt2" compile --dir "$out/res" -o "$out.res.zip"
        res+=("$out.res.zip")
        packages="$packages${packages:+:}$package"
      fi
      ;;
  esac
done < <(grep -v '^#' libraries.txt | tr -d '\r')
# ";" between the parts of a class path on Windows, ":" elsewhere.
sep=":"; [ -n "$bat" ] && sep=";"
classpath=$(IFS="$sep"; echo "${jars[*]}")
"$tools/aapt2" compile --dir res -o build/res.zip
cp "$clip" build/assets/camera.h265
"$tools/aapt2" link --debug-mode -A build/assets -I "$jar" --manifest AndroidManifest.xml --java build/gen -o build/base.apk \
  --auto-add-overlay -c en,xxxhdpi,xxhdpi,xhdpi,nodpi,anydpi --extra-packages "$packages" --proguard build/manifest.pro "${res[@]}" build/res.zip
javac -nowarn -source 17 -target 17 -XDstringConcat=inline -cp "$jar$sep$classpath" -d build/classes \
  $(find src build/gen -name '*.java') 2> >(grep -v -E 'system modules|^1 warning|--release' >&2)
(cd build/classes && jar cf ../app.jar .)
# The app is kept whole, as before; of the libraries only what it reaches. Names stay readable.
printf '%s\n' '-keep class org.soccercam.** { *; }' '-dontobfuscate' '-dontwarn javax.annotation.**' \
  '-dontwarn org.jetbrains.annotations.**' > build/app.pro
java -cp "$r8" com.android.tools.r8.R8 --release --min-api 26 --lib "$jar" --output build/dex \
  --pg-conf build/app.pro --pg-conf build/manifest.pro "${rules[@]}" build/app.jar "${jars[@]}"
(cd build/dex && jar uf ../base.apk classes*.dex)
"$tools/zipalign" -f 4 build/base.apk build/live-sender-debug.apk
key="$HOME/.android/debug.keystore"
if [ ! -f "$key" ]; then
  mkdir -p "$HOME/.android"
  keytool -genkeypair -keystore "$key" -storepass android -keypass android -alias androiddebugkey -dname "CN=Android Debug" \
    -keyalg RSA -keysize 2048 -validity 10000
fi
"$tools/apksigner$bat" sign --ks "$key" --ks-pass pass:android build/live-sender-debug.apk
echo "built build/live-sender-debug.apk"
