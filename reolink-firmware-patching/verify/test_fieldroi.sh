#!/bin/bash
# test_fieldroi.sh -- build fieldroi for the host and for the camera, and prove
# both give the PC model's answer.
#
# fieldroi.c is a hand-written copy of a network that normally runs under
# onnxruntime, plus a hand-written JPEG reader. A copy that is subtly wrong (one
# layer's weights read in the wrong order, a padding off by one, a Huffman table
# misbuilt) still prints ten plausible keypoints, so "it runs" proves nothing.
# This checks, in order:
#
#   1. host build, PPM input       == the real model's keypoints (0.5 px)
#   2. host build, JPEG input      ~= the PPM result (the JPEG is read at 1/8
#                                     scale, so rows may move; 64 rows allowed)
#   3. aarch64 build, JPEG input   == host build, JPEG input (same arithmetic,
#                                     so the same numbers)
#   4. refusals: truncated weights, grey / black / noise frames, flat green,
#      blue and navy frames, a truncated JPEG, and a JPEG with damaged picture
#      data -- each must exit non-zero AND print no config. Option values that
#      are not numbers, or that would switch a check off, are errors. A config
#      that cannot be written is exit 4, not 0.
#      Acceptances: the reference frame in black and white (a pitch is a pitch
#      without its colour; the outline follows the picture all the same), and,
#      with a fifth argument, a frame of a pitch that is not green (the blue
#      indoor dome).
#
# What this does NOT show: that the tool refuses everything that is not a
# pitch. The frames here are the ones EXP-ENC-13 measured; a real scene that is
# neither blank nor a pitch has to be tried on the tool, not assumed.
#
# Step 3 is the camera's real case: its build, its input format. It runs under
# qemu-aarch64-static, which proves the numbers and says nothing about how long
# the camera takes.
#
# Usage (under WSL / Linux; needs gcc, aarch64-linux-gnu-gcc, python3, qemu):
#   1. on any machine with the project env, write the weights, a reference from
#      the real model, and a JPEG of the same frame (REF.jpg, next to REF.txt):
#        uv run --with onnx python fieldroi/export_weights.py MODEL.onnx OUT.frw \
#            --reference FRAME.ppm REF.txt
#   2. bash verify/test_fieldroi.sh OUT.frw FRAME.ppm REF.txt REF.jpg
set -euo pipefail

USAGE="usage: $0 <weights.frw> <frame.ppm> <reference.txt> <same-frame.jpg> [blue-turf-frame.jpg]"
FRW="${1:?$USAGE}"
PPM="${2:?$USAGE}"
REF="${3:?$USAGE}"
JPG="${4:?$USAGE}"
BLUE="${5:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/../fieldroi/fieldroi.c"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

command -v qemu-aarch64-static > /dev/null \
    || { echo "ERROR: qemu-aarch64-static not installed; the camera build cannot be tested"; exit 1; }

echo "==> build (host + static aarch64), warnings are errors"
gcc -O3 -Wall -Wextra -Werror -o "$WORK/fieldroi_host" "$SRC" -lm
aarch64-linux-gnu-gcc -O3 -Wall -Wextra -Werror -static -o "$WORK/fieldroi_arm64" "$SRC" -lm

# Work on the local filesystem; inputs may sit on a slow mount.
cp "$FRW" "$WORK/w.frw"
cp "$PPM" "$WORK/frame.ppm"
cp "$JPG" "$WORK/frame.jpg"
cp "$REF" "$WORK/ref.txt"
cd "$WORK"

compare() { # <label> <expected dump> <got dump> <max px> <max score>
    python3 - "$@" <<'PY'
import re, sys
label, exp_path, got_path, max_px, max_score = sys.argv[1:6]
def load(path):
    out = []
    for line in open(path):
        m = re.match(r"kpt (\d+)\s+x\s+(\S+)\s+y\s+(\S+)\s+score (\S+)", line)
        if m:
            out.append(tuple(float(v) for v in m.groups()[1:]))
    return out
exp, got = load(exp_path), load(got_path)
if len(exp) != 10 or len(got) != 10:
    sys.exit(f"{label}: expected 10 keypoints each, got {len(exp)} and {len(got)}")
dk = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(exp, got))
ds = max(abs(a[2] - b[2]) for a, b in zip(exp, got))
print(f"    {label}: max keypoint difference {dk:.3f} px, max score difference {ds:.4f}")
if dk > float(max_px) or ds > float(max_score):
    sys.exit(f"{label}: MISMATCH (allowed {max_px} px, {max_score} score)")
PY
}
window() { sed -n 's/.*window rows \([0-9]*\)\.\.\([0-9]*\).*/\1 \2/p' "$1"; }

echo "==> 1) host build, PPM input, matches the real model"
./fieldroi_host w.frw frame.ppm > ppm.conf 2> host_ppm.txt \
    || { echo "    FAIL: refused the reference frame:"; tail -2 host_ppm.txt; exit 1; }
compare "host/ppm vs model" ref.txt host_ppm.txt 0.5 0.01
grep -E "window rows|colour at the middle|share of the claimed" host_ppm.txt | sed 's/^/    /'
grep -q '^enable=1$' ppm.conf || { echo "    FAIL: no enable=1 in the output"; exit 1; }

echo "==> 2) host build, JPEG input (1/8-scale read), lands on the same rows"
./fieldroi_host w.frw frame.jpg > jpg.conf 2> host_jpg.txt \
    || { echo "    FAIL: refused the JPEG of the same frame:"; tail -2 host_jpg.txt; exit 1; }
read -r PT PB < <(window host_ppm.txt)
read -r JT JB < <(window host_jpg.txt)
echo "    window rows: ppm $PT..$PB, jpeg $JT..$JB"
DT=$(( PT > JT ? PT - JT : JT - PT )); DB=$(( PB > JB ? PB - JB : JB - PB ))
[ "$DT" -le 64 ] && [ "$DB" -le 64 ] \
    || { echo "    FAIL: JPEG and PPM windows differ by $DT / $DB rows (64 allowed)"; exit 1; }

echo "==> 3) aarch64 build, JPEG input, equals the host build (qemu; takes minutes)"
qemu-aarch64-static ./fieldroi_arm64 w.frw frame.jpg > arm.conf 2> arm_jpg.txt \
    || { echo "    FAIL: the aarch64 build refused the frame:"; tail -2 arm_jpg.txt; exit 1; }
compare "aarch64/jpeg vs host/jpeg" host_jpg.txt arm_jpg.txt 0.01 0.0005
cmp -s jpg.conf arm.conf || { echo "    FAIL: aarch64 wrote a different roi.conf than the host"; exit 1; }
echo "    identical roi.conf"

echo "==> 4) it refuses what it must refuse"
refuses() { # <label> <weights> <frame>
    if ./fieldroi_host "$2" "$3" > out.conf 2> err.txt; then
        echo "    FAIL: $1 produced a window:"; sed 's/^/        /' out.conf; exit 1
    fi
    if [ -s out.conf ]; then
        echo "    FAIL: $1 exited non-zero but still wrote a config"; exit 1
    fi
    echo "    ok: $1 refused ($(tail -1 err.txt | cut -c1-90))"
}
python3 - <<'PY'
import os
hdr = b"P6\n768 384\n255\n"
open("grey.ppm", "wb").write(hdr + bytes([128]) * (768 * 384 * 3))
open("black.ppm", "wb").write(hdr + bytes(768 * 384 * 3))
open("noise.ppm", "wb").write(hdr + os.urandom(768 * 384 * 3))
# The reference frame with its colour taken out: what night vision would send.
# Same lines, same players, same outline for the model to find -- only the
# field-colour check stands between this and a config.
d = open("frame.ppm", "rb").read()
parts = d.split(None, 4)
w, h, px = int(parts[1]), int(parts[2]), parts[4][-int(parts[1]) * int(parts[2]) * 3:]
mono = bytearray()
for i in range(0, len(px), 3):
    y = (px[i] * 77 + px[i + 1] * 150 + px[i + 2] * 29) >> 8
    mono += bytes((y, y, y))
open("mono.ppm", "wb").write(b"P6\n%d %d\n255\n" % (w, h) + bytes(mono))
open("lawn.ppm", "wb").write(hdr + bytes((60, 140, 60)) * (768 * 384))
open("sky.ppm", "wb").write(hdr + bytes((110, 160, 230)) * (768 * 384))
open("navy.ppm", "wb").write(hdr + bytes((62, 68, 90)) * (768 * 384))
# The reference JPEG with 512 bytes of its picture data replaced, all of it
# still there: what a bad sector does. No 0xFF among the new bytes, so no
# marker appears and the file is not "short" -- the blocks just decode wrong.
import random
j = bytearray(open("frame.jpg", "rb").read())
sos = j.find(b"\xff\xda")
for seed in range(6):
    rnd = random.Random(seed)
    k = bytearray(j)
    at = sos + 64 + rnd.randrange(len(j) - sos - 64 - 512 - 16)
    k[at:at + 512] = bytes(rnd.randrange(255) for _ in range(512))
    open(f"damaged{seed}.jpg", "wb").write(bytes(k))
PY
head -c $(( $(stat -c %s w.frw) / 2 )) w.frw > half.frw
head -c $(( $(stat -c %s frame.jpg) / 2 )) frame.jpg > half.jpg
refuses "truncated weights" half.frw frame.ppm
refuses "uniform grey frame" w.frw grey.ppm
grep -q "does not follow the picture" err.txt \
    || { echo "    FAIL: the grey frame was refused for some other reason"; exit 1; }
refuses "black frame" w.frw black.ppm
# The frames the tool used to accept: one colour, nothing in them. The network
# returns its usual outline for each; only the follow check stands in the way.
for FLAT in lawn sky navy; do
    refuses "flat $FLAT-coloured frame" w.frw $FLAT.ppm
    grep -q "does not follow the picture" err.txt \
        || { echo "    FAIL: the flat $FLAT frame was refused for some other reason"; exit 1; }
done
refuses "noise frame" w.frw noise.ppm
refuses "truncated JPEG" w.frw half.jpg
grep -q "truncated" err.txt || { echo "    FAIL: the truncated JPEG was refused for some other reason"; exit 1; }
for SEED in 0 1 2 3 4 5; do
    refuses "JPEG with damaged picture data ($SEED)" w.frw "damaged$SEED.jpg"
    grep -qE "corrupt JPEG|truncated" err.txt \
        || { echo "    FAIL: the damaged JPEG got past the reader and was refused later, by luck"; exit 1; }
done
# A pitch with its colour taken out is still a pitch, and the bands belong in
# the same place. (Until EXP-ENC-13 this was refused as "not a colour", and so
# were real pitches: bleached turf, grass under a low sun.)
./fieldroi_host w.frw mono.ppm > mono.conf 2> mono.txt \
    || { echo "    FAIL: refused the reference frame in black and white:"; tail -2 mono.txt; exit 1; }
MT=$(sed -n 's/^y=//p' mono.conf)
[ $(( MT > PT ? MT - PT : PT - MT )) -le 64 ] \
    || { echo "    FAIL: black and white moved the window's top from $PT to $MT"; exit 1; }
echo "    ok: the reference frame in black and white is accepted, window top $MT (colour: $PT)"
# The colour check has no off switch. The old one must be gone, not ignored:
# asked for on a frame that IS accepted, it must be an error.
if ./fieldroi_host w.frw frame.ppm --min-green 0 > out.conf 2> err.txt || [ -s out.conf ]; then
    echo "    FAIL: --min-green 0 is still accepted"; exit 1
fi
grep -q "unknown option" err.txt || { echo "    FAIL: --min-green was refused for some other reason"; exit 1; }
echo "    ok: there is no option that turns the colour check off"
# Nor one that turns the keypoint check off, and a value that is not a number
# is an error rather than a quiet zero. All on the frame that is accepted.
for BAD in "--min-score 0" "--min-score -1" "--min-score nan" "--min-score abc" "--min-score 0,15" \
           "--min-score 1.5" "--qp abc" "--qp 40" "--qp -6x" "--pad-far -1" "--pad-near 2147483647" \
           "--pad-near 99999999999999999999"; do
    # shellcheck disable=SC2086
    if ./fieldroi_host w.frw frame.ppm $BAD > out.conf 2> err.txt || [ -s out.conf ]; then
        echo "    FAIL: '$BAD' was not refused cleanly"; exit 1
    fi
done
echo "    ok: option values that are not numbers, or out of range, are errors"
# Exit 0 must mean the config is all there.
set +e
./fieldroi_host w.frw frame.ppm --bands -10,-6,-3 > /dev/full 2> err.txt
RC=$?
set -e
[ "$RC" = 4 ] || { echo "    FAIL: writing the config to a full disk exited $RC, not 4"; exit 1; }
echo "    ok: a config that cannot be written is exit 4"
# The reference frame itself must follow comfortably, not scrape past.
FOLLOW=$(sed -n 's/.*the far line followed \([-0-9.]*\) of the way.*/\1/p' host_jpg.txt)
python3 -c "import sys; sys.exit(0 if float('$FOLLOW') >= 0.7 else 1)" \
    || { echo "    FAIL: the reference frame's far line followed only '$FOLLOW' of the shift"; exit 1; }
echo "    ok: on the reference frame the far line follows $FOLLOW of the shift"
if [ -n "$BLUE" ]; then
    cp "$BLUE" blue.jpg
    ./fieldroi_host w.frw blue.jpg --bands -10,-6,-3 > blue.conf 2> blue.txt \
        || { echo "    FAIL: refused the blue-turf frame:"; tail -2 blue.txt; exit 1; }
    grep -q '^win0=' blue.conf || { echo "    FAIL: no bands for the blue-turf frame"; exit 1; }
    echo "    ok: a blue pitch is accepted ($(grep -E 'colour at the middle' blue.txt | cut -c1-70);"
    echo "        $(grep -E 'share of the claimed' blue.txt))"
else
    echo "    SKIPPED: no blue-turf frame given (5th argument), so only green was shown to pass"
fi

echo "==> 5) --bands: three windows that tile the same rows, and the daemon takes them"
./fieldroi_host w.frw frame.ppm --bands -10,-6,-3 > bands.conf 2> bands.txt \
    || { echo "    FAIL: refused the reference frame with --bands:"; tail -2 bands.txt; exit 1; }
python3 - bands.conf "$PT" "$PB" <<'PY'
import re, sys
conf, top, bot = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
wins = {}
for line in open(conf):
    m = re.match(r"win(\d)=(\d+),(\d+),(\d+),(\d+),(-?\d+)$", line.strip())
    if m:
        wins[int(m.group(1))] = tuple(int(v) for v in m.groups()[1:])
if sorted(wins) != [0, 1, 2]:
    sys.exit(f"    FAIL: expected windows 0, 1 and 2, got {sorted(wins)}")
y = top
for i in range(3):
    x, wy, w, h, qp = wins[i]
    if (x, w) != (0, 7680) or wy != y or h < 16 or wy % 16:
        sys.exit(f"    FAIL: window {i} = {wins[i]} does not continue from row {y} at full width on the 16-row grid")
    y = wy + h
if y != bot:
    sys.exit(f"    FAIL: the bands end at row {y}, the one-window config ends at {bot}")
if [wins[i][4] for i in range(3)] != [-10, -6, -3]:
    sys.exit("    FAIL: the QP deltas are not the ones asked for, far band first")
print("    rows " + "  ".join(f"{wins[i][1]}..{wins[i][1] + wins[i][3]} ({wins[i][4]})" for i in range(3)))
PY
# The consumer is S37_RoiQp: run its own parser over both kinds of output.
accepts() { # <config> <build manifest line> -> prints the windows, or the reason
    ( export ROIQP_SOURCE_ONLY=1 ROIQP_CONF_DIR="$WORK/card" ROIQP_BUILD_INFO="$WORK/build"
      printf 'roiqp=%s\n' "$2" > "$WORK/build"
      # shellcheck disable=SC1091
      . "$HERE/../runtime/roiqp/S37_RoiQp"
      if parse_conf "$1"; then echo "ok [$C_WINS]"; else echo "rejected: $REASON"; fi )
}
GOT=$(accepts bands.conf "S37+kflow_videoenc_setroi_fix+multiwin")
[ "$GOT" = "ok [0 1 2]" ] || { echo "    FAIL: the daemon on a ten-window build says: $GOT"; exit 1; }
GOT=$(accepts bands.conf "S37+kflow_videoenc_setroi_fix")
case "$GOT" in rejected:*ten-window*) ;; *) echo "    FAIL: the daemon on a one-window build says: $GOT"; exit 1 ;; esac
GOT=$(accepts ppm.conf "S37+kflow_videoenc_setroi_fix")
[ "$GOT" = "ok [0]" ] || { echo "    FAIL: the daemon says of the one-window output: $GOT"; exit 1; }
echo "    ok: S37_RoiQp accepts the bands on a ten-window build, refuses them on a one-window build,"
echo "        and still accepts the one-window output"
for BAD in "-10,-6" "-10,-6,-3,-1" "-40,-6,-3" "far,mid,near"; do
    if ./fieldroi_host w.frw frame.ppm --bands "$BAD" > out.conf 2> err.txt || [ -s out.conf ]; then
        echo "    FAIL: --bands $BAD was not refused cleanly"; exit 1
    fi
done
echo "    ok: malformed --bands values are refused with no config"

echo
echo "PASS: fieldroi matches the model, reads the camera's format, and refuses the frames above."
