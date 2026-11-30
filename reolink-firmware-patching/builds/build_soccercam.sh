#!/bin/bash
# THE soccer-cam firmware builder. One pak, layered on STOCK, with everything
# the project recommends running:
#
#   - HTTP /downloadfile/ unlock                       (device, app)
#   - Main-stream bitrate cap -> <kbps>                (router, app)
#   - Free-space reserve 500MiB -> <reserve_gb> GiB    (libStorageFileManager, app)
#   - /etc/init.d/S99_NetState  v3    home/away recording, stub cleanup, and
#                                     periodic segment rollover while away      (rootfs)
#   - /usr/bin/recover_mp4 + /etc/init.d/S35_RecRecover   power-cut recovery   (rootfs)
#   - /usr/bin/lut2d_ioctl + /etc/init.d/S98_StitchCal    seam calibration: a
#                                     file drop on the SD card, re-applied at
#                                     every boot; a no-op until one exists     (rootfs)
#   - /etc/soccercam_build            what this pak is, readable over HTTP     (rootfs)
#   - the encoder layer, by running build_roi_qp.sh on the result:
#       kflow_videoenc.ko             picture-region quality (ten windows)      (rootfs)
#       /etc/init.d/S37_RoiQp         applies the regions in roi.conf; none
#                                     until that file exists on the card        (rootfs)
#       /etc/init.d/S38_FieldRoi      finds the field and sets three bands;
#                                     off until switched on in fieldroi.conf    (rootfs)
#       /etc/init.d/S39_Bitrate       35 Mbps while recording, the camera's
#                                     own rate otherwise                        (rootfs)
#
# One command, one pak. Until 2026-11-29 the encoder layer was a second command
# run on this builder's output; it still can be run on its own (build_roi_qp.sh).
#
# It was build_stitchcal.sh until 2026-11-29. Seam calibration is not a separate
# firmware: it is one of the things this one does. The narrower builders beside
# it (build_soccercam_comprehensive.sh, build_soccercam_v2.sh, build_netstate.sh,
# build_bitrate_cap.sh, build_http_unlock.sh) are the steps this was built up
# from; they still work and are kept for that, not as alternatives to choose
# between.
#
# NO ROOT SHELL UNLESS YOU ASK FOR ONE. Until 2026-11-29 this builder always
# installed /etc/init.d/S36_RootShell: /bin/sh on tcp/2323, no login, on every
# interface. Anyone on the camera's network could run anything as root, and on
# this firmware that includes reading the camera's admin name and password out
# of S99_NetState. It is now opt-in:
#
#   SOCCERCAM_ROOTSHELL=none      (default) no shell is installed
#   SOCCERCAM_ROOTSHELL=recovery  the shell listens on 192.168.0.3 only. That is
#                                 the address the camera boots on and KEEPS when
#                                 its main application fails to start (the
#                                 application is what asks for a network
#                                 address; docs/BRICK_POSTMORTEM.md). On a
#                                 healthy camera the address is gone moments
#                                 after boot and the shell cannot be reached;
#                                 on a bricked one it is a way back in over a
#                                 direct cable.
#   SOCCERCAM_ROOTSHELL=lan       the old behaviour, every interface. For a
#                                 camera under development, on a network you
#                                 control. runtime/camsh.py needs this.
#
# Any other value is an error. The manifest records the choice (rootshell=).
#
# WHY v3. The camera finalises an MP4 only when recording STOPS, so a power cut
# mid-session loses the entire session -- not a truncated tail, the whole file
# (2026-08-22: a ~435 MB main stream was absent from the card, df confirming the
# space was never consumed). v3 turns recording off and straight back on every
# ROLLOVER_SECS while away, bounding the loss to one interval. Measured on
# hardware, the toggle costs ~0.5 s of DUPLICATED content and drops no frames,
# because the pre-record buffer backfills it.
#
# WHY THIS NEEDS A FLASH AT ALL. /etc/init.d is squashfs and read-only, so the
# hook itself cannot be dropped onto the SD card. It is baked ONCE; every
# calibration afterwards is a few hundred bytes of anchors.txt copied to
# /mnt/sda/stitchcal/, no reflash. That is the S99_NetState pattern -- fixed
# script in firmware, mutable configuration on the card.
#
# The helper binary is baked too, rather than living on the SD card as the
# design first proposed. It is code, not configuration; baking it means the hook
# still works on a card that was reformatted, and it keeps the boot path from
# depending on a file an operator can delete. S98_StitchCal still prefers
# /mnt/sda/stitchcal/bin/lut2d_ioctl when present, so it can be iterated on
# without a reflash.
#
# GATES RUN BEFORE THE PAK IS USABLE, and each refuses rather than warns. The
# encoder layer adds its own (its daemons' tests, the patched kernel code run
# under an emulator, the checksum); these two are this builder's:
#   1. The boot chain (loader, fdt, atf, uboot, kernel) must be byte-identical
#      to stock. Enforced inside pak_repack.repack() itself, before a byte is
#      assembled and long before the CRC is computed -- a pak with a good CRC
#      and a damaged loader is indistinguishable from a good one until after you
#      have flashed it. Re-asserted here against the finished file.
#   2. verify/check_recording_default.sh -- the pak must not record at home.
#
# No sudo needed (unsquashfs -no-xattrs, mksquashfs -all-root). The encoder
# layer's kernel-code gate needs qemu-user and the aarch64 binutils as well;
# without them the build fails, it does not skip the gate.
#
# Usage:
#   [SOCCERCAM_ROOTSHELL=none|recovery|lan] [ROLLOVER_SECS=60] [SOCCERCAM_COMMIT=<hash>] \
#   bash build_soccercam.sh <stock.pak> <out.pak> <kbps> <user> <pass> <reserve_gb> <home_mac> [more_macs...]
#
# <user> and <pass> are the camera login S99_NetState uses to switch recording.
# They are baked into the pak in plain text: never share a pak you built.
#
# NOTE: <out.pak> MUST match the Reolink filename pattern or Local Upgrade
# rejects it regardless of contents:
#   IPC_NT15NA416MP.<build>_2505072124.Reolink-Duo-3-PoE.16MP.REOLINK_soccercam.pak
set -euo pipefail
STOCK="${1:?}"; OUT="${2:?}"; KBPS="${3:?}"; USER="${4:?}"; PASS="${5:?}"; RES_GB="${6:?}"; shift 6
HOME_MACS="$*"; [[ -n "$HOME_MACS" ]] || { echo "ERROR: home MAC required"; exit 1; }
# Absolute, because the build runs from a temporary directory.
[[ -f "$STOCK" ]] || { echo "ERROR: stock pak '$STOCK' not found" >&2; exit 1; }
STOCK="$(cd "$(dirname "$STOCK")" && pwd)/$(basename "$STOCK")"
[[ -d "$(dirname "$OUT")" ]] || { echo "ERROR: output directory '$(dirname "$OUT")' not found" >&2; exit 1; }
FINAL="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
[[ ! "$STOCK" -ef "$FINAL" ]] || { echo "ERROR: <out.pak> is the stock pak" >&2; exit 1; }
# A failed build must not leave an earlier pak of the same name where the new
# one was expected.
rm -f "$FINAL"
ROOTSHELL="${SOCCERCAM_ROOTSHELL:-none}"
case "$ROOTSHELL" in
  none)     ROOTSHELL_BIND="" ;;
  recovery) ROOTSHELL_BIND="192.168.0.3" ;;
  lan)      ROOTSHELL_BIND="0.0.0.0" ;;
  *) echo "ERROR: SOCCERCAM_ROOTSHELL must be none, recovery or lan, not '$ROOTSHELL'" >&2; exit 1 ;;
esac
case "$(basename "$OUT")" in
  IPC_NT15NA416MP.*_*.Reolink-Duo-3-PoE.16MP.REOLINK*.pak) : ;;
  *) echo "WARNING: output name '$(basename "$OUT")' does NOT match the Reolink pattern;" >&2
     echo "         the camera's Local Upgrade will reject it." >&2 ;;
esac

# Segment rollover interval, in seconds, baked in as the default. Overridable at
# runtime by dropping /mnt/sda/netstate/rollover_secs. 0 disables rollover.
# 60 s is the shipped default: measured on hardware, one rollover costs ~0.5 s of
# DUPLICATED content (the pre-record buffer backfills the toggle) and loses
# nothing, so a tight loss bound is close to free. See the v3 template header.
ROLLOVER_SECS="${ROLLOVER_SECS:-60}"
case "$ROLLOVER_SECS" in
  ''|*[!0-9]*) echo "ERROR: ROLLOVER_SECS must be a non-negative integer, got '$ROLLOVER_SECS'"; exit 1 ;;
esac
if [[ "$ROLLOVER_SECS" != 0 && "$ROLLOVER_SECS" -lt 15 ]]; then
  echo "ERROR: ROLLOVER_SECS=$ROLLOVER_SECS is below the 15 s floor the daemon enforces;"
  echo "       it would be silently ignored at runtime. Pick >=15, or 0 to disable."
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PAK_DIR="$ROOT/pak"
NS_TPL="$ROOT/runtime/netstate/S99_NetState_v3.template"
REC_SH="$ROOT/runtime/recover/S35_RecRecover"
REC_C="$ROOT/recover/recover_mp4.c"
SC_SH="$ROOT/runtime/stitchcal/S98_StitchCal"
RS_SH="$ROOT/runtime/rootshell/S36_RootShell"
LUT_C="$ROOT/vpe/lut2d_ioctl.c"
for x in "$NS_TPL" "$REC_SH" "$REC_C" "$SC_SH" "$LUT_C" "$RS_SH"; do
  [[ -f "$x" ]] || { echo "ERROR: missing $x"; exit 1; }
done
command -v aarch64-linux-gnu-gcc >/dev/null || { echo "ERROR: need aarch64-linux-gnu-gcc"; exit 1; }
WORK="$(mktemp -d)"; trap "rm -rf '$WORK'" EXIT; cd "$WORK"
# Steps 1-11 write the pak WITHOUT the encoder layer here, under the final name
# (the manifest records it); step 12 turns it into <out.pak>.
mkdir "$WORK/base"
OUT="$WORK/base/$(basename "$FINAL")"
HOME_MACS_LC=$(echo "$HOME_MACS" | tr 'A-Z' 'a-z')

echo "==> 1) extract app + rootfs"
python3 - "$STOCK" <<'PY'
import struct,sys
d=open(sys.argv[1],"rb").read()
for i,n in [(5,"rootfs"),(7,"app")]:
    b=0x18+i*0x48; off=struct.unpack("<Q",d[b+0x38:b+0x40])[0]; sz=struct.unpack("<Q",d[b+0x40:b+0x48])[0]
    open(n+"_stock.bin","wb").write(d[off:off+sz])
PY
unsquashfs -no-xattrs -d app_unpacked    -no-progress app_stock.bin    >/dev/null
unsquashfs -no-xattrs -d rootfs_unpacked -no-progress rootfs_stock.bin >/dev/null

echo "==> 2) HTTP /downloadfile/ unlock"
python3 - <<'PY'
SRC=(b"location /downloadfile/ {\n            internal;\n            limit_conn one 1;\n            limit_rate 1024k;\n            alias /mnt/sda/;\n        }")
DST=(b"location /downloadfile/ {\n           #internal;\n            limit_conn one 1;\n            limit_rate 0;    \n            alias /mnt/sda/;\n        }")
d=bytearray(open("app_unpacked/device","rb").read())
assert d.count(SRC)==2, f"http: expected 2, got {d.count(SRC)}"
open("app_unpacked/device","wb").write(bytes(d).replace(SRC,DST)); print("   http unlocked")
PY

echo "==> 3) bitrate cap -> ${KBPS}"
python3 - <<PY
OFF=0x6351c; SRC=bytes.fromhex("0b008652"); inst=0x5280000B|($KBPS<<5)
DST=bytes([inst&0xff,(inst>>8)&0xff,(inst>>16)&0xff,(inst>>24)&0xff])
d=bytearray(open("app_unpacked/router","rb").read())
assert bytes(d[OFF:OFF+4])==SRC, "bitrate site mismatch"
d[OFF:OFF+4]=DST; open("app_unpacked/router","wb").write(bytes(d)); print(f"   bitrate {$KBPS}")
PY

echo "==> 4) free-space reserve 500MiB -> ${RES_GB}GiB"
python3 - <<PY
OFF=0x44788; CUR=(0xd2a3e800).to_bytes(4,"little"); SO="app_unpacked/libStorageFileManager.so"
V=$RES_GB*(1<<30); enc=None
for sh in (0,16,32,48):
    imm=V>>sh
    if (imm<<sh)==V and 0<=imm<=0xffff: enc=(imm,sh); break
assert enc, f"{V} not single-movz"
imm,sh=enc; word=0xD2800000|((sh//16)<<21)|(imm<<5); new=word.to_bytes(4,"little")
d=bytearray(open(SO,"rb").read())
assert bytes(d[OFF:OFF+4])==CUR, "reserve site mismatch"
d[OFF:OFF+4]=new; open(SO,"wb").write(bytes(d)); print(f"   reserve {$RES_GB}GiB ({new.hex()})")
PY

echo "==> 5) install S99_NetState v3 (rollover=${ROLLOVER_SECS}s)"
python3 - <<PY
t=open("$NS_TPL").read().replace("%%HOME_MACS%%","$HOME_MACS_LC").replace("%%CAMERA_USER%%","$USER").replace("%%CAMERA_PASS%%","$PASS").replace("%%ROLLOVER_SECS%%","$ROLLOVER_SECS")
assert "%%" not in t, "unsubstituted placeholder left in S99_NetState"
import os; os.makedirs("rootfs_unpacked/etc/init.d",exist_ok=True)
open("rootfs_unpacked/etc/init.d/S99_NetState","w",newline="\n").write(t); os.chmod("rootfs_unpacked/etc/init.d/S99_NetState",0o755)
print(f"   S99_NetState ({len(t)}b)")
PY
# Gates on the daemon's actual code, comments stripped. Each of these encodes a
# failure that is invisible once flashed: the camera keeps answering, the log
# keeps looking healthy, and it simply is not recording.
NS_CODE="$(sed 's/#.*//' rootfs_unpacked/etc/init.d/S99_NetState)"
# The camera caps concurrent API sessions at 5 with a 3600 s lease. A rollover
# every minute that never releases its token exhausts the pool within minutes,
# after which SetRecV20 fails "please login first" and recording stops dead.
grep -q 'cmd=Logout' <<<"$NS_CODE" \
  || { echo "ERROR: S99_NetState never logs out -- the 5-session pool will be exhausted by rollovers"; exit 1; }
grep -q 'api_logout' <<<"$NS_CODE" \
  || { echo "ERROR: set_record_state does not release its session"; exit 1; }
awk '/^set_record_state\(\)/,/^}/' <<<"$NS_CODE" | grep -q 'api_logout' \
  || { echo "ERROR: set_record_state does not call api_logout -- sessions leak per call"; exit 1; }
# A rollover ends with "recording on". Anywhere but the away state that means
# recording at home, which is the standing thing this firmware must never do.
awk '/^do_rollover\(\)/,/^}/' <<<"$NS_CODE" | grep -q 'LAST_STATE' \
  || { echo "ERROR: do_rollover has no away-state guard -- it could enable recording at home"; exit 1; }
# The whole point is that the close reaches the card, not the page cache.
awk '/^do_rollover\(\)/,/^}/' <<<"$NS_CODE" | grep -qE '^[[:space:]]*sync([[:space:]]|$)' \
  || { echo "ERROR: do_rollover does not sync -- the closed segment may never reach the card"; exit 1; }
grep -q "ROLLOVER_SECS_DEFAULT=\"$ROLLOVER_SECS\"" <<<"$NS_CODE" \
  || { echo "ERROR: rollover default did not bake in as $ROLLOVER_SECS"; exit 1; }
# Which routers are home, and that the home clean-up leaves the day's folder
# for the recorder to write into: run against the template being installed.
if ! sh "$ROOT/verify/test_netstate_home.sh" > "$WORK/netstate_test.txt" 2>&1; then
  cat "$WORK/netstate_test.txt"
  echo "ERROR: verify/test_netstate_home.sh failed; not building a pak around this daemon"
  exit 1
fi
echo "   S99_NetState v3 gates passed (logout, away-guard, sync, default=${ROLLOVER_SECS}s; $(tail -1 "$WORK/netstate_test.txt"))"

echo "==> 6) build + install recover_mp4 (static aarch64) + boot script"
HELIX_SRC="$ROOT/recover/helix/ESP8266Audio/src/libhelix-aac"
HELIX_COMPAT="$ROOT/recover/helix/compat"
if [[ -d "$HELIX_SRC" && -f "$HELIX_COMPAT/Arduino.h" ]]; then
  echo "   building libhelix-aac -> recover_mp4 WITH best-effort audio recovery"
  HXB="$WORK/hx"; mkdir -p "$HXB"
  for c in "$HELIX_SRC"/*.c; do
    aarch64-linux-gnu-gcc -O2 -DNDEBUG -DARDUINO -Wno-format -ffunction-sections -fdata-sections \
      -I"$HELIX_COMPAT" -I"$HELIX_SRC" -c "$c" -o "$HXB/$(basename "$c" .c).o"
  done
  aarch64-linux-gnu-ar rcs "$HXB/libhelixaac.a" "$HXB"/*.o
  aarch64-linux-gnu-gcc -O2 -DNDEBUG -DARDUINO -static \
    -I"$HELIX_COMPAT" -I"$HELIX_SRC" \
    -o rootfs_unpacked/usr/bin/recover_mp4 "$REC_C" "$HXB/libhelixaac.a"
  AUDIO=yes
elif [[ "${ALLOW_NO_AUDIO:-0}" == "1" ]]; then
  echo "   ALLOW_NO_AUDIO=1: Helix AAC source absent -> VIDEO-ONLY recovery (-DNO_AUDIO)"
  aarch64-linux-gnu-gcc -O2 -DNDEBUG -DNO_AUDIO -static -o rootfs_unpacked/usr/bin/recover_mp4 "$REC_C"
  AUDIO=no
else
  # The comprehensive builder only warns here. That is fine when someone is
  # watching a terminal; it is not fine for a pak that gets flashed, because a
  # silent downgrade from audio=yes to audio=no is invisible afterwards and
  # costs the sound on every power-cut recovery. Fetch the source (see
  # recover/helix/README.md) or say ALLOW_NO_AUDIO=1 and mean it.
  echo "ERROR: Helix AAC source absent -- this pak would silently downgrade" >&2
  echo "       recover_mp4 to video-only. See recover/helix/README.md to fetch it," >&2
  echo "       or re-run with ALLOW_NO_AUDIO=1 to accept the downgrade." >&2
  exit 1
fi
chmod 755 rootfs_unpacked/usr/bin/recover_mp4
install -m 0755 "$REC_SH" rootfs_unpacked/etc/init.d/S35_RecRecover
echo "   recover_mp4 + S35_RecRecover installed"

echo "==> 6b) build + install lut2d_ioctl and S98_StitchCal"
aarch64-linux-gnu-gcc -O2 -Wall -Wextra -static \
    -o rootfs_unpacked/usr/bin/lut2d_ioctl "$LUT_C" -lm
chmod 755 rootfs_unpacked/usr/bin/lut2d_ioctl
file rootfs_unpacked/usr/bin/lut2d_ioctl | cut -d, -f1-3
# The helper must refuse to run without arguments rather than doing something;
# a boot hook that silently no-ops on a broken binary is the failure this whole
# path is trying to avoid.
if rootfs_unpacked/usr/bin/lut2d_ioctl >/dev/null 2>&1; then
  echo "ERROR: lut2d_ioctl with no arguments returned success"; exit 1
fi
install -m 0755 "$SC_SH" rootfs_unpacked/etc/init.d/S98_StitchCal
# Gates on the hook's actual code, comments stripped -- these encode the two
# invariants the whole design rests on, so they are checked in the build rather
# than trusted to review.
SC_CODE="$(sed 's/#.*//' rootfs_unpacked/etc/init.d/S98_StitchCal)"
grep -q '\$BIN" compose' <<<"$SC_CODE" \
  || { echo "ERROR: S98_StitchCal does not compose -- it would write a generated mesh"; exit 1; }
if grep -q 'require-baseline' <<<"$SC_CODE"; then
  echo "ERROR: the boot hook must NOT require a baseline match: one legitimate" >&2
  echo "       SetStitch would then disable it permanently (see S98 comments)." >&2
  exit 1
fi
grep -q 'give_up' <<<"$SC_CODE" \
  || { echo "ERROR: S98_StitchCal has no bounded failure path"; exit 1; }
# rcS runs S* scripts before the app mounts /dev/hd/sda1, so a hook that reads
# its config first exits silently on a read-only rootfs and leaves no trace.
# That shipped once; it does not ship again.
grep -q 'wait_for_sdcard' <<<"$SC_CODE" \
  || { echo "ERROR: S98_StitchCal must wait for /mnt/sda before reading config"; exit 1; }
awk '/^main\(\)/,/^}/' <<<"$SC_CODE" | grep -n 'wait_for_sdcard\|ANCHORS\|DISABLE' \
  | head -1 | grep -q 'wait_for_sdcard' \
  || { echo "ERROR: S98_StitchCal reads config before waiting for /mnt/sda"; exit 1; }
# Composing onto an already-corrected mesh silently doubles the shear, and the
# log looks healthy while it happens. The hook must recognise its own output.
grep -q 'APPLIED_SIG' <<<"$SC_CODE" \
  || { echo "ERROR: S98_StitchCal is not idempotent -- a re-run would double-apply"; exit 1; }
echo "   lut2d_ioctl + S98_StitchCal installed"

echo "==> 6d) root shell: SOCCERCAM_ROOTSHELL=$ROOTSHELL"
# A stock rootfs has no such script; make sure of it rather than assume it, so
# that "none" means none whatever base this is ever pointed at.
rm -f rootfs_unpacked/etc/init.d/S36_RootShell
if [[ "$ROOTSHELL" == "none" ]]; then
  if grep -rlE '^[^#]*tcpsvd' rootfs_unpacked/etc/init.d 2>/dev/null | grep -q .; then
    echo "ERROR: an init script in the base starts tcpsvd; refusing to call this pak shell-free:"
    grep -rlE '^[^#]*tcpsvd' rootfs_unpacked/etc/init.d
    exit 1
  fi
  echo "   no root shell installed"
else
  # The address is a line in the script, rewritten here and then read back.
  grep -qE '^BIND="192\.168\.0\.3"$' "$RS_SH" \
    || { echo "ERROR: $RS_SH no longer carries the BIND line this step rewrites"; exit 1; }
  sed "s/^BIND=\"192\\.168\\.0\\.3\"\$/BIND=\"$ROOTSHELL_BIND\"/" "$RS_SH" > rootfs_unpacked/etc/init.d/S36_RootShell
  chmod 755 rootfs_unpacked/etc/init.d/S36_RootShell
  grep -qxF "BIND=\"$ROOTSHELL_BIND\"" rootfs_unpacked/etc/init.d/S36_RootShell \
    || { echo "ERROR: S36_RootShell did not take the address $ROOTSHELL_BIND"; exit 1; }
  # The 2026-08-16 investigation builds asserted the netstate override at boot and
  # the camera recorded at home for hours. check_recording_default.sh catches that
  # at step 11; this is the same check one layer earlier, on the file we just
  # wrote, so the failure is attributed to the right script.
  if grep -qE '^[^#]*(touch|>|cp|echo).*netstate/override' rootfs_unpacked/etc/init.d/S36_RootShell; then
    echo "ERROR: S36_RootShell asserts the netstate override"; exit 1
  fi
  echo "   S36_RootShell installed: /bin/sh on $ROOTSHELL_BIND:2323, NO LOGIN"
fi

echo "==> 6c) bake build manifest (/etc/soccercam_build)"
COMMIT="${SOCCERCAM_COMMIT:-$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)}"
cat > rootfs_unpacked/etc/soccercam_build <<EOF
variant=soccercam
pak=$(basename "$OUT")
base=v3.0.0.4867_2505072124
kbps=$KBPS
reserve_gb=$RES_GB
netstate=v3
rollover_secs=$ROLLOVER_SECS
recover=yes
audio=$AUDIO
stitchcal=S98+lut2d_ioctl
rootshell=$ROOTSHELL${ROOTSHELL_BIND:+($ROOTSHELL_BIND:2323)}
commit=$COMMIT
EOF
chmod 644 rootfs_unpacked/etc/soccercam_build

echo "==> 7) repack app + rootfs"
mksquashfs app_unpacked    app_new.bin    -comp xz -b 262144 -noappend -no-progress -no-exports -all-root -mkfs-time 0 -all-time 0 >/dev/null
mksquashfs rootfs_unpacked rootfs_new.bin -comp xz -b 262144 -noappend -no-progress -no-exports -all-root -mkfs-time 0 -all-time 0 >/dev/null
ROOTFS_SZ=$(stat -c %s rootfs_new.bin)
echo "   rootfs $ROOTFS_SZ bytes"
[[ "$ROOTFS_SZ" -lt $((8*1024*1024)) ]] || { echo "ERROR: rootfs exceeds its 8 MiB partition"; exit 1; }

echo "==> 8) repack pak (boot chain asserted inside repack, before the CRC)"
PYTHONPATH="$PAK_DIR" python3 - <<PY
from pak_repack import repack, BootChainChanged
try:
    crc,size,_=repack("$STOCK","$OUT",swaps={"rootfs":open("rootfs_new.bin","rb").read(),"app":open("app_new.bin","rb").read()})
except BootChainChanged as e:
    raise SystemExit(f"REFUSING: {e}")
print(f"   wrote $OUT size={size} crc=0x{crc:08x}")
PY

echo "==> 9) verify CRC"
python3 "$PAK_DIR/reolink_crc.py" compute "$OUT"

echo "==> 10) GATE: boot chain byte-identical to stock"
python3 "$PAK_DIR/pak_repack.py" --check-boot-chain "$STOCK" "$OUT"

echo "==> 11) GATE: this pak must not record at home"
bash "$ROOT/verify/check_recording_default.sh" "$OUT"

echo "==> 12) the encoder layer (build_roi_qp.sh): picture regions, field bands, recording bitrate"
ROIQP_MULTIWIN=1 SOCCERCAM_COMMIT="$COMMIT" bash "$HERE/build_roi_qp.sh" "$OUT" "$FINAL"
[[ -f "$FINAL" ]] || { echo "ERROR: the encoder layer wrote no pak"; exit 1; }

echo "==> 13) GATE: the finished pak's boot chain is byte-identical to stock"
python3 "$PAK_DIR/pak_repack.py" --check-boot-chain "$STOCK" "$FINAL" \
  || { rm -f "$FINAL"; echo "ERROR: boot chain differs from stock; the pak was removed"; exit 1; }

echo "==================================================================="
echo " SOCCERCAM: $FINAL"
echo " Download unlock, bitrate cap, free-space reserve, home/away recording with"
echo " rollover, power-cut recovery, seam calibration, picture-region quality,"
echo " and a higher bitrate while recording."
echo " Boot chain verified identical to stock; recording defaults to off at home."
echo
echo " While recording the main stream runs at the rate in"
echo "   /etc/soccercam_bitrate.conf.default (35 Mbps as shipped: about 15.8 GB an"
echo "   hour against 9.4 GB at the camera's own limit). Change it without a"
echo "   reflash: /mnt/sda/soccercam/bitrate.conf (runtime/bitrate/bitrate.conf.example)."
echo " Picture regions do nothing until /mnt/sda/soccercam/roi.conf exists, and the"
echo "   field bands nothing until auto=1 is set in /mnt/sda/soccercam/fieldroi.conf."
echo
case "$ROOTSHELL" in
  none)
    echo " ROOT SHELL: none. Nothing listens on tcp/2323."
    echo "   Recovery from a camera that will not start is then by UART or by"
    echo "   reflashing; SOCCERCAM_ROOTSHELL=recovery keeps a way in over a cable." ;;
  recovery)
    echo " ROOT SHELL: /bin/sh, NO LOGIN, on 192.168.0.3:2323 only."
    echo "   Reachable only while the camera sits on its boot address, i.e. when"
    echo "   its application has not started. Unreachable on a healthy camera." ;;
  lan)
    echo " ********************************************************************"
    echo " ROOT SHELL: /bin/sh, NO LOGIN, on EVERY interface, tcp/2323."
    echo "   Anyone who can reach this camera can run anything on it as root and"
    echo "   read the admin login baked into this pak. Development use, on a"
    echo "   network you control. Do not take this build to a shared network."
    echo " ********************************************************************" ;;
esac
echo
echo " This pak contains the camera login you passed, in plain text. Do not share it."
echo
echo " S99_NetState v3: segments roll every ${ROLLOVER_SECS}s while AWAY, so an abrupt"
echo " power cut costs one interval instead of the whole session. Retune with a"
echo " file drop, no reflash:"
echo "   /mnt/sda/netstate/rollover_secs   seconds per segment (0 disables, min 15)"
echo
echo " After flashing, a calibration is a FILE DROP, not a reflash:"
echo "   /mnt/sda/stitchcal/anchors.txt   the correction"
echo "   /mnt/sda/stitchcal/disable       presence => hook exits 0, factory mesh"
echo "   /mnt/sda/stitchcal/log           what happened at boot"
echo "   /mnt/sda/stitchcal/state.json    what was applied, and against what baseline"
echo " With no anchors.txt the hook exits 0 and the mesh stays factory, so this"
echo " pak is a safe no-op until a calibration actually exists."
echo "==================================================================="
