"""The Duo 3's stock HTTP API calls the seam page uses: a snapshot and the
stitch scalars. Both work on stock and custom firmware."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Scalars:
    distance: float
    stitchXMove: int
    stitchYMove: int

    @classmethod
    def from_api(cls, d: dict) -> Scalars:
        return cls(float(d["distance"]), int(d["stitchXMove"]), int(d["stitchYMove"]))

    def to_api(self) -> dict:
        return {
            "distance": self.distance,
            "stitchXMove": self.stitchXMove,
            "stitchYMove": self.stitchYMove,
        }


def _api(host: str, user: str, password: str, cmd: str, body: list) -> list:
    qs = urllib.parse.urlencode({"cmd": cmd, "user": user, "password": password})
    req = urllib.request.Request(
        f"http://{host}/cgi-bin/api.cgi?{qs}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
        return json.loads(r.read().decode())


def get_stitch(host: str, user: str, password: str) -> tuple[Scalars, Scalars]:
    """Return (current, factory). The camera holds its own factory baseline."""
    rsp = _api(
        host,
        user,
        password,
        "GetStitch",
        [{"cmd": "GetStitch", "action": 1, "param": {"channel": 0}}],
    )
    v = rsp[0]["value"]["stitch"]
    i = rsp[0].get("initial", {}).get("stitch", v)
    return Scalars.from_api(v), Scalars.from_api(i)


def snap(host: str, user: str, password: str, out: Path) -> Path:
    """Save one full panorama JPEG from the camera's ``Snap`` command."""
    qs = urllib.parse.urlencode(
        {
            "cmd": "Snap",
            "channel": 0,
            "rs": "stitchcal",
            "user": user,
            "password": password,
        }
    )
    with urllib.request.urlopen(  # noqa: S310
        f"http://{host}/cgi-bin/api.cgi?{qs}", timeout=60
    ) as r:
        out.write_bytes(r.read())
    return out
