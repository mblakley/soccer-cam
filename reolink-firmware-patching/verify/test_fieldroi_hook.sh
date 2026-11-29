#!/bin/sh
# Offline test of runtime/roiqp/S38_FieldRoi: when it looks, what it accepts,
# and that it leaves the encoder at stock whenever it is not sure.
#
#   sh verify/test_fieldroi_hook.sh            (also: bash, dash, busybox sh)
#
# The hook is sourced with FIELDROI_SOURCE_ONLY=1. Its two touch points with the
# camera are replaced: snapshot() succeeds or fails as scripted, and
# run_detector() plays back a list of answers ("far near", or "refuse"). Waiting
# is instant and counted, and the hook's clock is that count, so "three minutes
# later" is a line in this file. The recording state is read by the hook's own code
# from a stand-in for S99_NetState's log, and every roi.conf it writes is parsed
# by S37_RoiQp's own parser.

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
HOOK="$HERE/../runtime/roiqp/S38_FieldRoi"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

FIELDROI_SOURCE_ONLY=1
FIELDROI_DIR="$WORK/card"
FIELDROI_WORK="$WORK/mem"
FIELDROI_DEFAULT="$HERE/../runtime/roiqp/fieldroi.conf.default"
FIELDROI_NETSTATE_LOG="$WORK/netstate.log"
FIELDROI_NETSTATE_INIT="$WORK/S99_NetState"
mkdir -p "$FIELDROI_DIR/bin"
# shellcheck disable=SC1090
. "$HOOK"

# --- stand-ins ---------------------------------------------------------------
SLEPT=0
LOOKS=0
ANSWERS=""      # one answer per look: "far:near", "refuse", or "nosnap"
STOP_AFTER=""   # seconds of waiting after which recording stops
clock() { echo "$SLEPT"; }
later() { SLEPT=$((SLEPT + $1)); }   # time passes between two passes of the daemon
pause() {
    SLEPT=$((SLEPT + $1))
    if [ -n "$STOP_AFTER" ] && [ $SLEPT -ge "$STOP_AFTER" ]; then
        echo "[t] state -> home: recording DISABLED" >>"$FIELDROI_NETSTATE_LOG"
        STOP_AFTER=""
    fi
}
next_answer() {
    ANSWER=${ANSWERS%% *}
    case "$ANSWERS" in *" "*) ANSWERS=${ANSWERS#* } ;; *) ANSWERS="" ;; esac
    [ -n "$ANSWER" ] || ANSWER=refuse
}
snapshot() {
    LOOKS=$((LOOKS + 1))
    # Were bands in force when this look was taken? One digit per look.
    if grep -q '^enable=1' "$ROI_CONF" 2>/dev/null; then BANDS_AT="${BANDS_AT}1"; else BANDS_AT="${BANDS_AT}0"; fi
    next_answer
    if [ "$ANSWER" = nosnap ]; then SNAP_WHY="scripted failure"; return 1; fi
    echo jpeg >"$1"
    SNAP_PATHS="$SNAP_PATHS $1"
}
run_detector() {
    if [ "$ANSWER" = refuse ]; then
        : >"$2"
        echo "fieldroi: REFUSED: scripted" >"$3"
        return 3
    fi
    FAR=${ANSWER%:*}; NEAR=${ANSWER#*:}
    echo "field rows $FAR..$NEAR  ->  window rows 0..1616 (5 far, 5 near keypoints)" >"$3"
    printf 'enable=1\npath=0\nmode=1\nframe_w=7680\nframe_h=2160\nwin0=0,%s,7680,256,-10\nwin1=0,%s,7680,320,-6\nwin2=0,%s,7680,384,-3\n' \
        "$FAR" "$((FAR + 256))" "$((FAR + 576))" >"$2"
}

# --- harness -----------------------------------------------------------------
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
logged() { grep -c -- "$1" "$LOG" 2>/dev/null; }
roi() {  # what S37_RoiQp makes of the roi.conf the hook left
    [ -f "$ROI_CONF" ] || { echo "none"; return; }
    ( ROIQP_SOURCE_ONLY=1; ROIQP_CONF_DIR="$WORK/s37"; ROIQP_BUILD_INFO="$WORK/build"
      export ROIQP_SOURCE_ONLY ROIQP_CONF_DIR ROIQP_BUILD_INFO
      printf 'roiqp=S37+kflow_videoenc_setroi_fix+multiwin\n' >"$WORK/build"
      # shellcheck disable=SC1091
      . "$HERE/../runtime/roiqp/S37_RoiQp"
      if parse_conf "$ROI_CONF"; then
          if [ "$C_ENABLE" -eq 1 ]; then echo "on far=$(echo "$C_WIN_0" | cut -d' ' -f2)"; else echo "off"; fi
      else echo "INVALID: $REASON"; fi )
}
boot() {  # boot <recording on|off> <settings lines...>  -- a fresh start
    REC=$1; shift
    rm -f "$CONF" "$ROI_CONF" "$LOG" "$TRIGGER" "$FIELDROI_NETSTATE_LOG"
    [ $# -gt 0 ] && printf '%s\n' "$@" >"$CONF"
    # A real script, so that "is it executable" is true on every filesystem.
    printf '#!/bin/sh\nexit 0\n' >"$BIN"; chmod 755 "$BIN"; echo weights >"$WEIGHTS"
    ( cd "$FIELDROI_DIR/bin" && md5sum fieldroi field_outline_v2.frw >fieldroi.md5 )
    printf 'USER="admin"\nPASS="x"\n' >"$FIELDROI_NETSTATE_INIT"
    if [ "$REC" = on ]; then echo "[t] state -> away: recording ENABLED (TIMING all-on)" >"$FIELDROI_NETSTATE_LOG"
    else echo "[t] state -> home: recording DISABLED" >"$FIELDROI_NETSTATE_LOG"; fi
    STATE=off; WARNED=""; SLEPT=0; LOOKS=0; ANSWERS=""; STOP_AFTER=""
    BANDS=0; NEXT_LOOK=0; UNCONFIRMED=0; CHECKED=""; CHECKED_BAD=""; BANDS_AT=""; SNAP_PATHS=""
    rm -rf "$FIELDROI_WORK"
}
go() { tick >/dev/null; }

echo "off by default"
boot on
ANSWERS="200:1400 200:1400"
go
check "no settings file: the baked default is auto=0, nothing is looked at, roi.conf untouched" "$LOOKS $(roi)" "0 none"
boot on auto=0
echo "enable=1" >"$ROI_CONF"
go
check "auto=0 leaves a roi.conf written by hand exactly as it is" "$LOOKS $(cat "$ROI_CONF")" "0 enable=1"

echo "a camera that is already in place"
boot on auto=1
ANSWERS="200:1400 212:1391"
go
check "waits the default 60 s before the first look" "$SLEPT" 60
check "two looks that agree install the bands of the second" "$LOOKS $(roi)" "2 on far=212"
# Everything under the card's directory is served over HTTP with no login.
check "the snapshots were written outside the card's directory" \
    "$(for P in $SNAP_PATHS; do case "$P" in "$FIELDROI_DIR"/*) echo card ;; *) echo mem ;; esac; done | sort -u | tr '\n' ' ')" "mem "
check "  and none is left behind, there or on the card" \
    "$(find "$FIELDROI_WORK" "$FIELDROI_DIR" -name '*.jpg' | wc -l | tr -d ' ')" 0
check "  the card holds the settings' effects and the log, nothing else" \
    "$(ls "$FIELDROI_DIR" | tr '\n' ' ')" "bin fieldroi.conf fieldroi.log roi.conf "
check "  and the file says who wrote it" "$(head -1 "$ROI_CONF" | cut -c1-25)" "# written by S38_FieldRoi"
LOOKS=0; SLEPT=0
go
check "nothing more happens while the recording carries on" "$LOOKS $SLEPT" "0 0"

echo "a camera still being put up"
boot on auto=1 settle_secs=30
ANSWERS="900:2100 520:1700 204:1398 210:1405"
go
check "settle_secs is honoured" "$SLEPT" 30
check "looks that disagree are not used; the first pair that agrees is" "$LOOKS $(roi)" "4 on far=210"
boot on auto=1
ANSWERS="200:1400 300:1400 400:1400 500:1400 600:1400 600:1400"
go
check "five looks, each 100 rows from the last: gives up, bands off" "$LOOKS $(roi) $(logged 'no two looks in a row agreed')" "5 off 1"
boot on auto=1
ANSWERS="200:1400 200:1500"
go
check "a near edge that moved 100 rows is a disagreement too" "$(roi)" "off"
boot on auto=1
ANSWERS="200:1400 296:1496"
go
check "96 rows is still agreement (measured: 30 rows look to look, 81 across a game)" "$(roi)" "on far=296"

echo "refusals and failures"
boot on auto=1
ANSWERS="refuse refuse refuse refuse refuse"
go
check "the detector refuses every frame: bands off" "$LOOKS $(roi)" "5 off"
boot on auto=1
ANSWERS="200:1400 refuse 204:1404 206:1398"
go
check "a refusal between two looks breaks the pair; the next two agree" "$LOOKS $(roi)" "4 on far=206"
boot on auto=1
ANSWERS="nosnap 200:1400 nosnap 200:1400 200:1400"
go
check "a failed snapshot breaks the pair as well" "$LOOKS $(roi)" "5 on far=200"
boot on auto=1
rm -f "$BIN"
go
go
check "auto=1 with no detector on the card: logged once, nothing written" "$LOOKS $(roi) $(logged 'are missing')" "0 none 1"
boot on auto=1
rm -f "$SUMS"
go
check "a detector with no checksums beside it is not run" "$LOOKS $(logged 'are missing')" "0 1"
boot on auto=1
echo "a flipped bit" >>"$WEIGHTS"
ANSWERS="200:1400 200:1400"
go
go
check "weights that do not match their checksum: not run, said once" "$LOOKS $(roi) $(logged 'does not match fieldroi.md5')" "0 none 1"
( cd "$FIELDROI_DIR/bin" && md5sum fieldroi field_outline_v2.frw >fieldroi.md5 )
go
check "  and run again once the files and the checksums agree" "$LOOKS $(roi)" "2 on far=200"
boot on auto=1 bands=-10,-6
go
go
check "a malformed settings file switches the hook off, with the reason, said once" "$LOOKS $(roi) $(logged 'REJECTED')" "0 none 1"
boot on auto=1 bands=-99,0,77
go
check "QP deltas outside -32..31 are rejected here, not five snapshots later" "$LOOKS $(logged 'REJECTED.*outside -32..31')" "0 1"
boot on auto=1 settle_secs=060
go
check "a number with a leading zero is rejected" "$LOOKS $(logged 'REJECTED')" "0 1"
boot on auto=1 auto=0
go
check "the same key twice is rejected" "$LOOKS $(logged 'REJECTED.*given twice')" "0 1"
boot on
printf 'auto=1' >"$CONF"
ANSWERS="200:1400 200:1400"
go
check "a settings file whose only line has no newline after it still counts" "$LOOKS $(roi)" "2 on far=200"
boot on auto=1
mkdir "$ROI_CONF.new"   # roi.conf cannot be replaced: a full or read-only card
ANSWERS="200:1400 200:1400"
go
check "roi.conf cannot be written: no look is taken, and the log says so" "$LOOKS $(logged 'ERROR: could not write')" "0 1"
rmdir "$ROI_CONF.new"
boot on auto=1 settle_secs=60 surprise=1
go
check "so does an unknown key" "$LOOKS $(logged 'REJECTED')" "0 1"

echo "recording stops"
boot on auto=1
ANSWERS="200:1400 200:1400"
go
echo "[t] state -> home: recording DISABLED" >>"$FIELDROI_NETSTATE_LOG"
go
check "the bands are turned off when recording stops" "$(roi)" "off"
echo "[t] state -> away: recording ENABLED (TIMING all-on)" >>"$FIELDROI_NETSTATE_LOG"
ANSWERS="500:1700 505:1702"
LOOKS=0
go
check "the next recording is detected afresh" "$LOOKS $(roi)" "2 on far=505"
boot on auto=1
STOP_AFTER=20
ANSWERS="200:1400 200:1400"
go
check "recording that stops during the settle wait: no look is taken" "$LOOKS $(roi)" "0 off"

boot on auto=1
STOP_AFTER=70   # the settle wait is 60 s; the pause after the first refusal passes 70
ANSWERS="refuse 200:1400 200:1400"
go
check "recording that stops between looks: no further look is taken" "$LOOKS $(roi)" "1 off"

echo "looking again while the recording runs"
boot on auto=1
ANSWERS="200:1400 210:1405 205:1400 198:1410"
go
later 179
go
check "nothing is looked at before the first re-look is due" "$LOOKS" 2
later 1
go
check "three minutes after the bands went in it looks again; the field is where it was" \
    "$LOOKS $(roi) $(logged 're-look: field rows 205..1400, still where')" "3 on far=210 1"
later 899
go
check "then not again until relook_secs (900) has passed" "$LOOKS" 3
later 1
go
check "  and then it does" "$LOOKS $(roi)" "4 on far=210"

boot on auto=1
# The camera lay on the grass for the first two looks and was put up afterwards.
ANSWERS="900:2100 905:2098 204:1398 210:1405"
go
check "(bands installed for the wrong view)" "$(roi)" "on far=905"
later 180
go
check "the re-look sees the field somewhere else: new bands, from that look and one more that agrees" \
    "$LOOKS $(roi) $(logged 'the field has moved in the picture')" "4 on far=210 2"
check "  the old bands stayed in until that one more look, and were replaced in one step" "$BANDS_AT" "0011"

boot on auto=1
ANSWERS="200:1400 200:1400 500:1700 800:2000 805:2003"
go
later 180
go
check "the look that was to settle it disagrees too: the old bands come off, and it goes on looking" \
    "$LOOKS $BANDS_AT $(roi)" "5 00110 on far=805"
boot on auto=1
ANSWERS="200:1400 200:1400 500:1700 refuse refuse refuse refuse refuse"
go
later 180
go
check "  and if nothing agrees after that, the encoder is at stock" "$LOOKS $BANDS_AT $(roi)" "8 00110000 off"

boot on auto=1
ANSWERS="200:1400 200:1400 refuse 203:1398"
go
later 180
go
check "one re-look that is refused costs nothing: the bands stay" "$LOOKS $(roi) $(logged 'the bands stay for now')" "3 on far=200 1"
later 299
go
check "  it looks again five minutes later, not sooner" "$LOOKS" 3
later 1
go
check "  and that look confirms them" "$LOOKS $(roi) $(logged 'still where the bands were installed')" "4 on far=200 1"

boot on auto=1
ANSWERS="200:1400 200:1400 refuse nosnap refuse refuse refuse refuse refuse"
go
later 180
go
later 300
go
check "two re-looks in a row that tell nothing: bands off, and detection starts over" \
    "$(roi) $(logged 'two in a row that could not confirm') $(logged 'no two looks in a row agreed')" "off 1 1"
ANSWERS="200:1400 204:1396"
later 300
go
check "  and it keeps trying every five minutes, so the bands come back" "$(roi)" "on far=204"

boot on auto=1
ANSWERS="refuse refuse refuse refuse refuse 200:1400 204:1400"
go
check "(the camera was not up yet: gave up, encoder at stock)" "$LOOKS $(roi)" "5 off"
later 299
go
check "a detection that gave up is not retried before five minutes" "$LOOKS" 5
later 1
go
check "  and then it is, so a camera put up late still gets bands" "$LOOKS $(roi)" "7 on far=204"

boot on auto=1 relook_secs=0
ANSWERS="200:1400 200:1400 900:2100"
go
later 100000
go
check "relook_secs=0: it never looks again" "$LOOKS $(roi)" "2 on far=200"
boot on auto=1 relook_secs=30
go
check "relook_secs shorter than a detection takes is rejected" "$LOOKS $(logged 'REJECTED.*relook_secs')" "0 1"

boot on auto=1
ANSWERS="200:1400 200:1400 200:1400"
go
echo "[t] state -> home: recording DISABLED" >>"$FIELDROI_NETSTATE_LOG"
go
later 5000
go
check "after recording stops nothing more is looked at" "$LOOKS $(roi)" "2 off"

echo "not recording, and the manual trigger"
boot off auto=1
ANSWERS="200:1400 200:1400"
go
check "at home (not recording) nothing is looked at" "$LOOKS $(roi)" "0 none"
: >"$TRIGGER"
go
check "fieldroi.now runs a detection at once, with no settle wait" "$LOOKS $SLEPT $(roi)" "2 0 on far=200"
check "  and the trigger file is consumed" "$([ -f "$TRIGGER" ] && echo there || echo gone)" "gone"
boot off auto=0
: >"$TRIGGER"
go
check "the trigger does nothing while auto=0" "$LOOKS $(roi)" "0 none"
check "  but it is used up, and the log says it was ignored" \
    "$([ -f "$TRIGGER" ] && echo there || echo gone) $(logged 'fieldroi.now ignored')" "gone 1"
printf 'auto=1\n' >"$CONF"
echo "[t] state -> away: recording ENABLED (TIMING all-on)" >>"$FIELDROI_NETSTATE_LOG"
ANSWERS="200:1400 200:1400"
go
check "  so switching the hook on later starts with the settle wait, not that old trigger" "$SLEPT $LOOKS" "60 2"

echo "the hook's bands do not outlive the hook"
boot on auto=1
ANSWERS="200:1400 200:1400"
go
check "(bands installed)" "$(roi)" "on far=200"
printf 'auto=0\n' >"$CONF"
go
check "auto=0 saved while its bands are on: they are turned off" "$(roi) $(logged 'turning off the bands')" "off 1"
boot on auto=1
ANSWERS="200:1400 200:1400"
go
printf 'auto=1\nsettle_secs=sixty\n' >"$CONF"
go
check "a typo saved while its bands are on: they are turned off too" "$(roi) $(logged 'REJECTED')" "off 1"
boot on auto=1
ANSWERS="200:1400 200:1400"
go
rm -f "$BIN"
go
check "the detector removed from the card while its bands are on: turned off" "$(roi)" "off"
boot on auto=0
printf '%s\n' "# by hand" enable=1 path=0 mode=1 win0=0,128,7680,256,-10 >"$ROI_CONF"
go
check "a hand-written roi.conf that is on is still left alone with auto=0" "$(roi)" "on far=128"

echo "the recording state is this boot's"
boot on auto=1
{
    echo "[t] state -> away: recording ENABLED (TIMING all-on)"     # the last game; it ended in a power cut
    echo "[t] ===== netstate daemon (v3 +stub-clean +rollover) starting ====="
} >"$FIELDROI_NETSTATE_LOG"
ANSWERS="200:1400 200:1400"
go
check "ENABLED from before the last netstate start is not acted on" "$LOOKS $(roi)" "0 none"
echo "[t] state -> home: recording DISABLED" >>"$FIELDROI_NETSTATE_LOG"
go
check "  nor is anything done when this boot says DISABLED" "$LOOKS $(roi)" "0 none"
echo "[t] state -> away: recording ENABLED (TIMING all-on)" >>"$FIELDROI_NETSTATE_LOG"
go
check "  and this boot's own ENABLED starts the detection" "$LOOKS $(roi)" "2 on far=200"

echo "switching it on in the middle of a game"
boot on auto=0
go
printf 'auto=1\n' >"$CONF"
ANSWERS="200:1400 200:1400"
go
check "auto=1 written while recording starts a detection" "$LOOKS $(roi)" "2 on far=200"

echo "the shipped files"
boot on
cp "$HERE/../runtime/roiqp/fieldroi.conf.example" "$CONF"
ANSWERS="200:1400 200:1400"
go
check "fieldroi.conf.example is accepted as written and turns the hook on" "$(roi)" "on far=200"

echo
if [ $FAILS -eq 0 ]; then
    echo "fieldroi hook: passed ($CHECKS checks)"
    exit 0
fi
echo "fieldroi hook: $FAILS of $CHECKS checks FAILED"
exit 1
