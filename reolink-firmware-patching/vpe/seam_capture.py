#!/usr/bin/env python3
"""Live capture of the seam's two sensor layers, over the camera's probe shell.

Camera access for Soccer Cam's seam-calibration page (`/stitch`), split out of
`video_grouper/stitch/seam_layers.py`: the page keeps the math and the file and
synthetic sources, and loads this module only when the camera add-on is
enabled (see `README.md` in this directory). It returns raw bytes; the page
turns them into layer pairs.

Read-only: `pull_strip()` pulls a frame descriptor and releases it, then reads
physical memory. `pull_sensor_views()` asks the vendor's own per-sensor snap.
"""

from __future__ import annotations

import functools
import http.server
import re
import socketserver
import threading
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Transport constants -- specific to the strip source, used only by capture().
# --------------------------------------------------------------------------

#: VIDEOPROC 2's out[1] port. out[0] is the fused panorama and is contended;
#: out[1] carries the pre-blend pair and no other consumer pulls it.
ISF_ROOT_PATH = 0x00930000
ISF_PORT_PATH = 0x00930001

#: `arg[4]` of the pull ioctl is a **millisecond timeout**, not a flag word.
#: 200 ms is ~4 frame intervals at the port's 20 Hz, so it waits for a real
#: frame rather than racing the producer, and still bounds a stuck request.
PULL_TIMEOUT_MS = 200

#: The strip's Y plane: 256 x 2160, stride == width, linear. Also the dump
#: length, which /dev/mem requires to start 4 KB aligned.
STRIP_PACKED_W = 256
STRIP_H = 2160
STRIP_Y_BYTES = STRIP_PACKED_W * STRIP_H  # 0x87000

CAM_TMP = "/mnt/tmp"


class LayerCaptureError(RuntimeError):
    """A live capture failed; the message says why."""


# --------------------------------------------------------------------------
# Live capture
# --------------------------------------------------------------------------


def _camsh() -> Any:
    """The sanctioned shell client, imported late so file/synthetic work without it."""
    import importlib
    import sys

    runtime = Path(__file__).resolve().parents[1] / "runtime"
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    return importlib.import_module("camsh")


def _sh() -> Any:
    return _camsh().sh


@functools.lru_cache(maxsize=4)
def _helper_dir() -> Path:
    """Where the two camera-side helper binaries are expected to be built."""
    return Path(__file__).resolve().parents[1] / "builds" / "out"


def _serve_dir(directory: Path) -> tuple[socketserver.TCPServer, int]:
    """A one-shot HTTP server so the camera can `wget` the helpers.

    There is no `base64` on the device, so pushing a binary through the shell
    means octal `printf` per byte -- minutes, and fragile. Serving the directory
    and issuing one `wget` per file is a single round trip and the file arrives
    byte-exact. The server binds all interfaces because the camera has to reach
    it, and lives only for the length of the upload.
    """
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(directory)
    )
    httpd = socketserver.TCPServer(("0.0.0.0", 0), handler)  # noqa: S104
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, int(httpd.server_address[1])


def _local_ip_towards(host: str) -> str:
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((host, 80))
        return str(s.getsockname()[0])
    finally:
        s.close()


def ensure_helpers(host: str, names: tuple[str, ...], helper_dir: Path | None) -> None:
    """Upload the pull/dump helpers if they are not already resident.

    They are *not* baked into the firmware and are not expected to be: this is
    an investigation surface, so it is uploaded when wanted and removed after.
    Skipped entirely when the camera already has a byte-identical copy.
    """
    import hashlib

    sh = _sh()
    src = helper_dir or _helper_dir()
    missing = []
    for name in names:
        local = src / name
        if not local.is_file():
            raise LayerCaptureError(
                f"camera helper {name!r} is not built. Expected it at {local}. "
                f"Build it from {name}.c (see README.md here) or use the file source."
            )
        want = hashlib.md5(local.read_bytes()).hexdigest()  # noqa: S324 -- integrity
        got = sh(f"md5sum {CAM_TMP}/{name} 2>/dev/null | cut -d' ' -f1", host=host)
        if want not in got:
            missing.append((name, want))
    if not missing:
        return
    httpd, port = _serve_dir(src)
    try:
        ip = _local_ip_towards(host)
        cmds = " && ".join(
            f"wget -q -O {CAM_TMP}/{n} http://{ip}:{port}/{n} && chmod 755 {CAM_TMP}/{n}"
            for n, _ in missing
        )
        sh(f"{cmds} && echo UPLOADED", host=host, timeout=60)
    finally:
        httpd.shutdown()
        httpd.server_close()
    for name, want in missing:
        got = sh(f"md5sum {CAM_TMP}/{name} | cut -d' ' -f1", host=host)
        if want not in got:
            raise LayerCaptureError(
                f"{name} did not arrive intact: wanted {want}, camera reports {got.strip()!r}"
            )


_PHYS_RE = re.compile(r"phys_Y\[168\]\s*=\s*(0x[0-9a-fA-F]+)")


def pull_strip(
    host: str,
    *,
    helper_dir: Path | None = None,
    keep_helpers: bool = False,
) -> tuple[bytes, str]:
    """Pull one pre-blend pair off the camera, as (packed Y bytes, buffer address).

    THE ONE THING THAT MUST NOT BE SPLIT UP. The port's Y buffer address rotates
    over at least five buffers, and an address seen on an earlier pull gets
    *repurposed for another producer*. Dumping a remembered address therefore
    yields a foreign buffer that still looks like a plausible image -- one such
    read was a 2560-wide frame that only gave itself away under a stride scan.
    So the pull and the dump go out as ONE shell invocation, and the address
    never crosses back into Python before it has been used.

    The pull ioctl returns -14 whatever happens; the real result is `arg[0]`,
    which the helper reports. `pemdump` mmaps /dev/mem, so the physical offset
    must be 4 KB aligned -- an unaligned start silently produces no file, which
    is why the transfer is verified by size rather than by exit status.
    """
    camsh = _camsh()
    sh = camsh.sh
    ensure_helpers(host, ("isfpull2", "pemdump"), helper_dir)
    dump = f"{CAM_TMP}/seamlayers.bin"
    # Clearing the stale dump is its OWN invocation, and must stay that way.
    # `camsh.check()` refuses any command that contains both `rm` and a glob
    # metacharacter, scanning the whole string -- and the pull command below
    # contains `phys_Y[168]` in its sed expression. Combining them trips the
    # guard on a `[` that is nowhere near the `rm`. The guard is right to be
    # blunt about deleting things, so the command moves rather than the rule.
    sh(f"rm -f {dump}", host=host)
    one_shot = (
        f"A=$({CAM_TMP}/isfpull2 {PULL_TIMEOUT_MS} "
        f"0x{ISF_ROOT_PATH:08x} 0x{ISF_PORT_PATH:08x} "
        f"| sed -n 's/.*phys_Y\\[168\\][ ]*= \\(0x[0-9a-f]*\\).*/\\1/p' | sed -n 2p); "
        f"echo ADDR=$A; "
        f'[ -n "$A" ] && {CAM_TMP}/pemdump $A 0x{STRIP_Y_BYTES:x} {dump}; '
        f"echo SIZE=$(wc -c < {dump} 2>/dev/null || echo 0)"
    )
    out = sh(one_shot, host=host, timeout=60)
    addr = ""
    size = 0
    for line in out.splitlines():
        if line.startswith("ADDR="):
            addr = line[5:].strip()
        elif line.startswith("SIZE="):
            try:
                size = int(line[5:].strip())
            except ValueError:
                size = 0
    if not addr:
        raise LayerCaptureError(
            "the pull returned no buffer address for out[1]. The port may not be "
            f"producing. Helper said:\n{out.strip()}"
        )
    if size != STRIP_Y_BYTES:
        raise LayerCaptureError(
            f"dump of {addr} is {size} B, expected {STRIP_Y_BYTES} B -- "
            "an unaligned or refused /dev/mem read produces a short or absent file"
        )
    # `cat` over the probe shell is binary-safe and needs no base64 on either end.
    blob = camsh.sh_bytes(f"cat {dump}", host=host, timeout=120)
    if len(blob) < STRIP_Y_BYTES:
        raise LayerCaptureError(
            f"retrieved {len(blob)} B of {STRIP_Y_BYTES} B from {dump}"
        )
    if not keep_helpers:
        # Exact paths only. Globs inside /mnt/tmp are how a cleanup step once
        # deleted 236 GB of recordings; camsh refuses them and so does this.
        sh(
            f"rm -f {dump} {CAM_TMP}/isfpull2 {CAM_TMP}/pemdump; echo CLEANED",
            host=host,
        )
    return blob, addr


#: The vendor's own per-sensor snap. Message 13010, not 13003: 13003 hardcodes a
#: task class that can only ever build `yuv_snap`. The parameter must be exactly
#: 32 hex characters or the call returns -803. Success is silent; failure prints
#: `to:SNAP error,ret :-822`.
RPC_SNAP_MSG = 13010
RPC_SNAP_PARAM = "02" + "0" * 30
RPC_SNAP_SETTLE_S = 5


def pull_sensor_views(host: str, *, keep: bool = False) -> tuple[bytes, bytes, str]:
    """Ask the camera for one matched per-sensor still: (left, right, stamp).

    Needs no upload, no build and no login: `rpctool` is already on the device.
    The two files share a timestamp when they are a matched pair, which is the
    only thing that makes them comparable, so a mismatched pair is refused
    rather than shown.

    `/mnt/tmp` is a 55 MB tmpfs, so the files are removed by exact path after
    retrieval -- never by glob.
    """
    camsh = _camsh()
    sh = camsh.sh
    cmd = (
        "export LD_LIBRARY_PATH=/lib:/usr/lib:/usr/local/lib:/mnt/app; "
        f"/mnt/app/rpctool -s -t SNAP -c {RPC_SNAP_MSG} -m {RPC_SNAP_PARAM} 2>&1; "
        f"sleep {RPC_SNAP_SETTLE_S}; "
        "ls -1 /mnt/tmp/01_*.jpg /mnt/tmp/02_*.jpg 2>/dev/null"
    )
    out = sh(cmd, host=host, timeout=90)
    if "error" in out.lower():
        raise LayerCaptureError(f"the per-sensor snap refused:\n{out.strip()}")
    found: dict[str, dict[str, str]] = {}
    for line in out.splitlines():
        line = line.strip()
        m = re.match(r"^(/mnt/tmp/(0[12])_(\d+)\.jpg)$", line)
        if m:
            found.setdefault(m.group(3), {})[m.group(2)] = m.group(1)
    matched = sorted(k for k, v in found.items() if "01" in v and "02" in v)
    if not matched:
        raise LayerCaptureError(
            "the snap produced no matched 01_/02_ pair in /mnt/tmp. "
            f"Shell said:\n{out.strip()}"
        )
    stamp = matched[-1]
    paths = found[stamp]
    blobs = {}
    for side, key in (("left", "01"), ("right", "02")):
        blob = camsh.sh_bytes(f"cat {paths[key]}", host=host, timeout=120)
        if len(blob) < 1024:
            raise LayerCaptureError(f"{paths[key]} came back as {len(blob)} B")
        blobs[side] = blob
    if not keep:
        sh(f"rm -f {paths['01']} {paths['02']}; echo CLEANED", host=host)
    return blobs["left"], blobs["right"], stamp
