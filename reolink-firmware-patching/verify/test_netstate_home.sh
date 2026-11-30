#!/bin/sh
# Offline test of two things in runtime/netstate/S99_NetState_v3.template that
# decide whether the camera records:
#
#   - which routers count as home (the baked-in list plus home_macs.txt), and
#   - that the home clean-up does not remove the day's recording folder, which
#     the camera's recorder does not make again.
#
#   sh verify/test_netstate_home.sh            (also: bash, dash, busybox sh)
#
# The template cannot be sourced whole: it starts its loop. The functions under
# test are cut out of it by name, so this runs the template's own text.

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TPL="$HERE/../runtime/netstate/S99_NetState_v3.template"
WORK=$(mktemp -d) || WORK=""
# Without a directory of its own this would write next to wherever it was run.
[ -n "$WORK" ] && [ -d "$WORK" ] || { echo "FAIL: no temporary directory (is mktemp installed?)"; exit 1; }
trap 'rm -rf "$WORK"' EXIT

fn() { sed -n "/^$1() {/,/^}/p" "$TPL"; }
for F in home_macs is_home_mac clean_home_stubs; do
    [ -n "$(fn $F)" ] || { echo "FAIL: $F() not found in the template"; exit 1; }
done
eval "$(fn home_macs)"
eval "$(fn is_home_mac)"

FAILS=0
CHECKS=0
check() {  # check <what> <got> <want>
    CHECKS=$((CHECKS + 1))
    if [ "$2" = "$3" ]; then
        echo "  [ok] $1"
    else
        echo "  [FAIL] $1"
        echo "         got:  $2"
        echo "         want: $3"
        FAILS=$((FAILS + 1))
    fi
}
home() { if is_home_mac "$1"; then echo home; else echo away; fi; }

HOME_MACS_DEFAULT="aa:bb:cc:00:00:01 aa:bb:cc:00:00:02"
HOME_MACS_FILE="$WORK/home_macs.txt"

echo "which routers are home"
rm -f "$HOME_MACS_FILE"
check "with no file, the built-in addresses are home" "$(home aa:bb:cc:00:00:01) $(home aa:bb:cc:00:00:02)" "home home"
check "  and any other router is away, so the camera records" "$(home 11:22:33:44:55:66)" "away"
check "  whatever the case of the address the camera reports" "$(home AA:BB:CC:00:00:01)" "home"
printf '# the new router\n11:22:33:44:55:66\n\n  DE:AD:BE:EF:00:01   # the mesh point\n' >"$HOME_MACS_FILE"
check "an address in the file is home too" "$(home 11:22:33:44:55:66) $(home de:ad:be:ef:00:01)" "home home"
check "  the file ADDS: the built-in addresses are still home" "$(home aa:bb:cc:00:00:01)" "home"
check "  and a router in neither list is still away" "$(home 99:99:99:99:99:99)" "away"
: >"$HOME_MACS_FILE"
check "an empty file changes nothing (it used to mean 'no home at all')" "$(home aa:bb:cc:00:00:01) $(home 11:22:33:44:55:66)" "home away"
printf 'this is not an address\n11:22:33:44:55\n11-22-33-44-55-66\nzz:22:33:44:55:66\n\n' >"$HOME_MACS_FILE"
check "lines that are not a MAC address are ignored" "$(home aa:bb:cc:00:00:01) $(home 11:22:33:44:55:66) $(home_macs | wc -l | tr -d ' ')" "home away 2"
printf '11:22:33:44:55:66' >"$HOME_MACS_FILE"
check "a last line with no newline after it still counts" "$(home 11:22:33:44:55:66)" "home"
check "an unknown router is never home because of an empty candidate" "$(home '')" "away"

echo "the home clean-up"
REC_DIR="$WORK/Mp4Record"
NOCLEAN_FILE="$WORK/no_stub_clean"
CLEAN_RAN=""
LOGGED="$WORK/log.txt"
log() { echo "$*" >>"$LOGGED"; }
eval "$(fn clean_home_stubs)"
mkdir -p "$REC_DIR/2026-08-22" "$REC_DIR/2026-11-29"
echo old >"$REC_DIR/2026-08-22/RecM_old.mp4"
echo new >"$REC_DIR/2026-11-29/RecM_stub.mp4"
echo new >"$REC_DIR/2026-11-29/RecS_stub.mp4"
# "this boot" started between the two: the old game is older, the stubs newer
touch -d '2026-08-22 12:00:00' "$REC_DIR/2026-08-22/RecM_old.mp4"
BOOT_EPOCH=$(( $(date +%s) - 600 ))
clean_home_stubs
check "recordings from this boot are removed" "$(ls "$REC_DIR/2026-11-29" | wc -l | tr -d ' ')" 0
check "  an earlier day's recording is not touched" "$(cat "$REC_DIR/2026-08-22/RecM_old.mp4")" old
check "  and the emptied day's folder is still there, for the recorder to write into" \
    "$([ -d "$REC_DIR/2026-11-29" ] && echo there || echo GONE)" there
check "the clean-up function contains no rmdir at all" "$(fn clean_home_stubs | sed 's/#.*//' | grep -c 'rmdir')" 0

echo
if [ $FAILS -eq 0 ]; then
    echo "netstate home: passed ($CHECKS checks)"
    exit 0
fi
echo "netstate home: $FAILS of $CHECKS checks FAILED"
exit 1
