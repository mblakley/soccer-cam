#!/bin/sh
# Offline test of runtime/bitrate/S39_Bitrate: when it sets the rate, what it
# sends, that it reads the result back, and that it leaves the encoder alone
# whenever it is not sure.
#
#   sh verify/test_bitrate_daemon.sh            (also: bash, dash, busybox sh)
#
# The daemon is sourced with BITRATE_SOURCE_ONLY=1. Its touch points with the
# kernel are replaced by a model of the encoder's rate-control table, which,
# like the camera, shows a new rate a moment after the write, not at once. Its
# rows are copied from the camera (/proc/vencrc/info, build 4928), byte for
# byte including the stray carriage returns the kernel puts at the start of
# the row for stream 0. (The first version of this model left them out, the
# test passed, and on the camera the daemon could not read the table at all.)
#   stock      "0  EVBR(s)   40/20( 53)     20/1        41943040   25/35/51 ..."
#   after cmd  "0  EVBR(m)   40/20( 53)     20/1        70000000    8/35/51 ..."
# The recording state is read by the daemon's own code from a stand-in for
# S99_NetState's log.

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DAEMON="$HERE/../runtime/bitrate/S39_Bitrate"
WORK=$(mktemp -d) || WORK=""
# Without a directory of its own this would write next to wherever it was run.
[ -n "$WORK" ] && [ -d "$WORK" ] || { echo "FAIL: no temporary directory (is mktemp installed?)"; exit 1; }
trap 'rm -rf "$WORK"' EXIT

BITRATE_SOURCE_ONLY=1
BITRATE_DIR="$WORK/card"
BITRATE_DEFAULT="$HERE/../runtime/bitrate/bitrate.conf.default"
BITRATE_NETSTATE_LOG="$WORK/netstate.log"
mkdir -p "$BITRATE_DIR"
# shellcheck disable=SC1090
. "$DAEMON"

# --- the model ---------------------------------------------------------------
M_GOP=40; M_KP=20; M_FPS=20
M_BITS=41943040     # bits per keyframe interval: 20,971,520 bps x 40 / 20
M_MINQP=25
M_MODE=s
SENT=0
LAST_CMD=""
LATE=1              # the row shows a write after this many waits (camera: 1)
PEND_LEFT=0
PAUSES=0
DEAF=0              # 1: the node takes the write and nothing changes
BROKEN=0            # 1: the write itself fails
NO_TABLE=0          # 1: the table cannot be read
read_rc() {
    [ $NO_TABLE -eq 1 ] && return 1
    printf 'H26xenc rate control version v0.1.94\r\n'
    printf 'chn   mode      gop/kp     frame rate  bitrate(gop)    I qp      P qp    weight   c.pos    still qp    m.aq  bt  m.size  m.r  qp\n'
    printf '\r===  =======  ===========  ==========  ============  ========  ========  =======  =====  ============  ====  ==  ======  ===  ==\n'
    printf '\r  0  EVBR(%s)   %s/%s( 53)     %s/1        %s   %s/35/51  %s/35/51    0/10    ---   32/32/32(-4)   -2    2  3145728    0  28\n' \
        "$M_MODE" "$M_GOP" "$M_KP" "$M_FPS" "$M_BITS" "$M_MINQP" "$M_MINQP"
    echo "  1  EVBR(s)   80/40(106)     20/1         4194304   20/26/40  20/26/45    0/10    ---   32/32/32(-4)   -2    2  3145728    0  28"
    echo "  3  EVBR(s)   40/20( 53)     20/1         4194304   20/26/40  20/26/45    0/10    ---   32/32/32(-4)   -2    2  3145728    0  28"
}
send_cmd() {
    SENT=$((SENT + 1))
    LAST_CMD=$1
    [ $BROKEN -eq 1 ] && return 1
    [ $DEAF -eq 1 ] && return 0
    # shellcheck disable=SC2086
    set -- $1
    # vdoenc setevbr path enable static BYTES FPS*1000 GOP KP initI MINI maxI ...
    PEND_BITS=$(($6 * 8 * $8 / ($7 / 1000)))
    PEND_MINQP=${11}
    PEND_LEFT=$LATE
    return 0
}
pause() {
    PAUSES=$((PAUSES + 1))
    [ $PEND_LEFT -gt 0 ] || return 0
    PEND_LEFT=$((PEND_LEFT - 1))
    if [ $PEND_LEFT -eq 0 ]; then
        M_BITS=$PEND_BITS; M_MINQP=$PEND_MINQP; M_MODE=m
    fi
}

# --- harness -----------------------------------------------------------------
FAILS_T=0
CHECKS=0
check() {  # check <what> <got> <want>
    CHECKS=$((CHECKS + 1))
    if [ "$2" = "$3" ]; then
        echo "  [ok] $1"
    else
        echo "  [FAIL] $1"
        echo "         got:  $2"
        echo "         want: $3"
        FAILS_T=$((FAILS_T + 1))
    fi
}
logged() { grep -c -- "$1" "$LOG" 2>/dev/null; }
boot() {  # boot <recording on|off|none> <settings lines...>
    REC=$1; shift
    rm -f "$CONF" "$LOG" "$BITRATE_NETSTATE_LOG"
    [ $# -gt 0 ] && printf '%s\n' "$@" >"$CONF"
    echo "[t] ===== netstate daemon (v3 +stub-clean +rollover) starting =====" >"$BITRATE_NETSTATE_LOG"
    case "$REC" in
        on)  echo "[t] state -> away: recording ENABLED (TIMING all-on)" >>"$BITRATE_NETSTATE_LOG" ;;
        off) echo "[t] state -> home: recording DISABLED" >>"$BITRATE_NETSTATE_LOG" ;;
    esac
    M_GOP=40; M_KP=20; M_FPS=20; M_BITS=41943040; M_MINQP=25; M_MODE=s
    SENT=0; LAST_CMD=""; DEAF=0; BROKEN=0; NO_TABLE=0; LATE=1; PEND_LEFT=0; PAUSES=0
    OURS=0; APP_BPS=0; FAILS=0; WARNED=""; GAVE_UP=0; LAST_MINQP=""; LAST_WANT=0
}
go() { tick >/dev/null; }
rec_on() { echo "[t] state -> away: recording ENABLED (TIMING all-on)" >>"$BITRATE_NETSTATE_LOG"; }
rec_off() { echo "[t] state -> home: recording DISABLED" >>"$BITRATE_NETSTATE_LOG"; }

echo "the shipped default"
boot on
go
check "with no settings file on the card the baked default applies while recording" \
    "$M_BITS $SENT" "$(( $(sed -n 's/^mbps=//p' "$BITRATE_DEFAULT") * 1000000 * 2 )) 1"
check "  and the command is the one proven on the camera, with the row's own gop and frame rate" \
    "$(echo "$LAST_CMD" | cut -d' ' -f1-3,5-8)" "vdoenc setevbr 0 0 $(( $(sed -n 's/^mbps=//p' "$BITRATE_DEFAULT") * 125000 )) 20000 40"

echo "while recording"
boot on mbps=35 min_qp=20
go
check "the rate is set and read back: 35 Mbps is 70,000,000 bits per two-second interval" "$M_BITS $M_MINQP" "70000000 20"
check "  the log says what it was and what it is" "$(logged 'recording at 35 Mbps (the application.s rate was 20971520 bps)')" 1
SENT=0
go; go; go
check "nothing more is written while the encoder keeps that rate" "$SENT" 0
M_BITS=41943040; M_MINQP=25; M_MODE=s    # the application rebuilt the encode path
go
check "when the application puts its own rate back, it is set again" "$M_BITS $(logged 'changed under us')" "70000000 1"
printf 'mbps=30\nmin_qp=20\n' >"$CONF"
go
check "a new rate in the file is applied while recording" "$M_BITS" 60000000
printf 'mbps=30\nmin_qp=25\n' >"$CONF"
go
check "so is a new quantiser floor on its own" "$M_MINQP" 25
check "  and neither is reported as the encoder changing under us" "$(logged 'changed under us')" 1

echo "an encoder that is slow to show the new rate"
boot on mbps=35
go
check "the read-back waits before it looks (the camera shows the old rate for a moment)" "$PAUSES $OURS $(logged ERROR)" "1 1 0"
boot on mbps=35
LATE=4
go
check "a rate that shows up on the fourth look is still a success, from one write" "$M_BITS $SENT $OURS $(logged ERROR)" "70000000 1 1 0"
check "  and the application's rate remembered is the one from before the write" "$APP_BPS" 20971520
boot on mbps=35
LATE=9
go
check "one that has not shown up after five looks is an error" "$PAUSES $OURS $(logged 'ERROR: asked for 70000000')" "5 0 1"

echo "a different keyframe interval or frame rate"
boot on mbps=30
M_GOP=20; M_KP=10; M_BITS=20971520
go
check "with a one-second interval the row shows half as many bits, and that is what is asked for" \
    "$M_BITS $(echo "$LAST_CMD" | cut -d' ' -f8-9) $OURS $(logged ERROR)" "30000000 20 10 1 0"
SENT=0
go
check "  and it is recognised as already set on the next pass" "$SENT" 0
boot on mbps=30
M_FPS=15; M_GOP=30; M_KP=15; M_BITS=41943040
go
check "at 15 fps the frame rate sent is 15000 and the interval 30 frames" \
    "$(echo "$LAST_CMD" | cut -d' ' -f7-8) $M_BITS $OURS $(logged ERROR)" "15000 30 60000000 1 0"

echo "not recording"
boot off mbps=35
go
check "at home nothing is written" "$SENT $M_BITS" "0 41943040"
rec_on
go
check "when recording starts the rate goes up" "$M_BITS" 70000000
rec_off
go
check "when recording stops the application's rate is put back" "$M_BITS $M_MINQP $(logged 'back to the application.s rate, 20971520 bps')" "41943040 25 1"
SENT=0
go
check "  once, not on every pass" "$SENT" 0
boot none mbps=35
go
check "before S99_NetState has said anything this boot, nothing is written" "$SENT" 0
boot on mbps=35
echo "[t] ===== netstate daemon (v3 +stub-clean +rollover) starting =====" >>"$BITRATE_NETSTATE_LOG"
go
check "  'recording' left in the log by the previous boot does not count" "$SENT" 0
rec_off
go
rec_on
go
check "  this boot's own lines do" "$M_BITS" 70000000

echo "switched off, and bad settings"
boot on mbps=0
go
check "mbps=0 leaves the encoder alone" "$SENT $(logged 'mbps=0')" "0 1"
boot on mbps=35
go
printf 'mbps=0\n' >"$CONF"
go
check "mbps=0 saved during a recording puts the application's rate back" "$M_BITS" 41943040
reject() {  # reject <what> <reason fragment> <settings lines...>
    W=$1; WHY=$2; shift 2
    boot on "$@"
    go; go
    check "$W" "$SENT $M_BITS $(logged "REJECTED.*$WHY")" "0 41943040 1"
}
reject "a rate above the tested maximum is rejected" "mbps must be" mbps=60
reject "a rate at or below what the camera does anyway is rejected" "mbps must be" mbps=20
reject "a floor below 8" "min_qp must be" mbps=35 min_qp=4
reject "a floor above the stock 25" "min_qp must be" mbps=35 min_qp=30
reject "a number with a leading zero" "malformed line" mbps=035
reject "an unknown key" "unknown key" mbps=35 turbo=1
reject "the same key twice" "given twice" mbps=35 mbps=30
reject "text where a number belongs" "malformed line" mbps=fast
boot on
printf 'mbps=35' >"$CONF"
go
check "a last line with no newline after it still counts" "$M_BITS" 70000000
boot on mbps=35
go
printf 'mbps=fast\n' >"$CONF"
go
check "settings that turn bad during a recording put the application's rate back" "$M_BITS $(logged 'REJECTED')" "41943040 1"

echo "an encoder that does not do as asked"
boot on mbps=35
DEAF=1
go
check "the write is taken but the row does not change: an error, and nothing is claimed" \
    "$OURS $(logged 'ERROR: asked for 70000000') $(logged 'recording at 35')" "0 1 0"
go; go
check "three tries, then it gives up for this recording and says so" "$SENT $(logged 'giving up after 3 tries')" "3 1"
SENT=0
go; go
check "  and stops writing" "$SENT" 0
DEAF=0
rec_off; go; rec_on; go
check "the next recording gets a fresh try" "$M_BITS" 70000000
boot on mbps=35
BROKEN=1
go
check "a write the node refuses is an error, not a success" "$OURS $(logged 'ERROR: write to')" "0 1"
boot on mbps=35
NO_TABLE=1
go
check "a table that cannot be read: nothing is written" "$SENT $(logged 'cannot read the encoder.s rate')" "0 1"

echo "the shipped files"
boot on
cp "$HERE/../runtime/bitrate/bitrate.conf.example" "$CONF"
go
check "bitrate.conf.example is accepted as written" "$(logged 'REJECTED') $OURS" "0 1"

echo
if [ $FAILS_T -eq 0 ]; then
    echo "bitrate daemon: passed ($CHECKS checks)"
    exit 0
fi
echo "bitrate daemon: $FAILS_T of $CHECKS checks FAILED"
exit 1
