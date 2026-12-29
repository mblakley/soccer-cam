#!/bin/bash
# Build Soccer-Cam for the Mac: video_grouper/dist/Soccer-Cam.app, and the disk image
# people download, Soccer-Cam-<version>.dmg, beside it.
#
#   uv sync --extra dev --extra tray && scripts/build_mac_app.sh
#
# The app is signed "ad hoc", without an Apple developer account: macOS then asks the
# person to allow it once (docs/GETTING_STARTED.md).
set -euo pipefail
cd "$(dirname "$0")/.."

dist=video_grouper/dist
app=$dist/Soccer-Cam.app

uv run --no-sync python build_native_loader.py build_ext --inplace
uv run --no-sync python -c "from video_grouper.ball_tracking import secure_loader as s; assert s._NATIVE_AVAILABLE, 'secure_loader did not load the compiled module'"
# Git LFS leaves a small text file where the model should be.
if [ "$(stat -f %z video_grouper/models/person.onnx)" -lt 1000000 ]; then
    echo "video_grouper/models/person.onnx is not the model: run git lfs pull" >&2
    exit 1
fi

# The fast ball search's small model gets a second copy that the Neural Engine can run.
fast_search=video_grouper/models/fast_search
rm -f "$fast_search/hare-neural-engine.onnx"
if [ -f "$fast_search/hare.onnx" ]; then
    uv run --no-project --python 3.13 --with onnx==1.24.0 --with onnxconverter-common==1.16.0 \
        python scripts/make_neural_engine_copy.py "$fast_search"
fi

uv run --no-sync pyinstaller --noconfirm --distpath "$dist" --workpath video_grouper/build \
    video_grouper/installer/SoccerCam.spec
codesign --verify --deep --strict "$app"

version=$(/usr/libexec/PlistBuddy -c "Print CFBundleShortVersionString" "$app/Contents/Info.plist")
image=$dist/Soccer-Cam-$version.dmg
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
ditto "$app" "$folder/Soccer-Cam.app"
ln -s /Applications "$folder/Applications"
rm -f "$image"
hdiutil create -volname Soccer-Cam -srcfolder "$folder" -format ULFO -ov "$image"
echo "$image"
