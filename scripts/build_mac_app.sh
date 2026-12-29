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
fast_search=video_grouper/models/fast_search
# Git LFS leaves a small text file where a model should be.
for model in video_grouper/models/person.onnx "$fast_search/hare.onnx"; do
    if [ "$(stat -f %z "$model")" -lt 1000000 ]; then
        echo "$model is not the model: run git lfs pull" >&2
        exit 1
    fi
done

# The Neural Engine needs a copy of its own of the fast ball search's small model.
uv run --no-project --python 3.13 --with onnx==1.24.0 --with onnxconverter-common==1.16.0 \
    python scripts/make_neural_engine_copy.py "$fast_search"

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
# "Resource busy" now and then, while macOS itself still looks at the new files.
for try in 1 2 3 4 5; do
    hdiutil create -volname Soccer-Cam -srcfolder "$folder" -format ULFO -ov "$image" && break
    [ "$try" -lt 5 ] || exit 1
    sleep 10
done
echo "$image"
