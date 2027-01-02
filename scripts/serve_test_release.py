"""Local stand-in for GitHub Releases API. Used for host-PC E2E
tests of the auto-upgrade flow without having to cut a real release.

Usage (a CI build's artifact: SoccerCamSetup.exe with its version.json):

    uv run python scripts/serve_test_release.py \\
        --exe path/to/artifact/SoccerCamSetup.exe \\
        --port 9876

Then set SOCCER_CAM_UPDATE_API_URL in the environment of both Windows services
(docs/DEVELOPMENT.md, "Testing an upgrade locally") to

    http://127.0.0.1:9876/repos/mblakley/soccer-cam/releases/latest

On 0.6.0 and older, set Settings -> APP -> update_api_url on the dashboard.

The release is advertised under the installer's OWN version, read from the
``version.json`` CI writes beside it. Once the install has updated, it runs the
version it is offered, so its next check finds nothing newer: no reinstall
loop. A dev build's tag is written ``vX.Y.Z.devN``, the one way that installs up
to 1.0.0 read too. ``--version`` may only repeat that version. Remove the address when
done.

``--legacy-bootstrap`` is for an install from before dev builds carried their
own version: it reports 0.0.0 and reads only vX.Y.Z tags, so it can never take
a dev build's release. This advertises the build as v0.0.1 instead, which
that install takes once; the build it installs reports its real dev version,
which is above 0.0.1, so it is not offered the build again.

The service's UpdateCheckProcessor will hit this server next tick and
have the updater download the .exe, verify its digest (which we compute
fresh at startup), and spawn the installer.

The server mimics the *real* GitHub Releases API surface (Content-
Type, asset.digest, browser_download_url, streaming Content-Length
on the asset download) so the same code path exercised here is the
one that runs against production github.com. Tampering with the
served bytes via ``--tamper`` exercises the digest-mismatch refusal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from packaging.version import Version

logger = logging.getLogger("serve_test_release")


def _compute_digest(path: Path) -> tuple[str, int]:
    """Return (``sha256:hex``, size_bytes) for the .exe served."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return f"sha256:{h.hexdigest()}", size


def build_app(
    exe_path: Path,
    version: str,
    *,
    owner: str = "mblakley",
    repo: str = "soccer-cam",
    tamper: bool = False,
) -> FastAPI:
    """Construct the FastAPI app. Exposed for tests that want to
    drive the server in-process via FastAPI TestClient."""
    if not exe_path.exists():
        raise FileNotFoundError(f"Installer not found at {exe_path}")

    digest, size = _compute_digest(exe_path)
    logger.info("Serving v%s digest=%s size=%dB", version, digest, size)
    if tamper:
        logger.warning(
            "TAMPER MODE: served bytes will have one byte flipped. "
            "Digest verification SHOULD refuse to install."
        )

    app = FastAPI(title="serve_test_release", version=version)

    @app.get(f"/repos/{owner}/{repo}/releases/latest")
    def releases_latest(request: Request) -> JSONResponse:
        # Bare-minimum subset of the real GitHub Releases response
        # shape -- the fields our updater actually reads.
        return JSONResponse(
            headers={
                "Content-Type": "application/json",
                "X-GitHub-Media-Type": "github.v3; format=json",
            },
            content={
                "tag_name": f"v{Version(version)}",
                "name": f"Soccer-Cam {version}",
                "published_at": datetime.now(UTC).isoformat(),
                "body": f"Local test release v{version}. Served by serve_test_release.py.",
                "draft": False,
                "prerelease": False,
                "assets": [
                    {
                        "name": "SoccerCamSetup.exe",
                        "browser_download_url": (
                            f"http://{request.url.hostname}:{request.url.port}"
                            "/assets/SoccerCamSetup.exe"
                        ),
                        "size": size,
                        "digest": digest,
                        "content_type": "application/octet-stream",
                    }
                ],
            },
        )

    @app.get("/assets/SoccerCamSetup.exe")
    def asset_download() -> StreamingResponse:
        def stream():
            with exe_path.open("rb") as f:
                first = True
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    if tamper and first:
                        chunk = bytes([chunk[0] ^ 0x01]) + chunk[1:]
                        first = False
                    yield chunk

        return StreamingResponse(
            stream(),
            media_type="application/octet-stream",
            headers={"Content-Length": str(size)},
        )

    # /healthz lets E2E tests poll-wait for the server to be ready
    # without race conditions.
    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # Catch-all 404 helps debug bad SOCCER_CAM_UPDATE_API_URL values.
    @app.get("/{path:path}")
    def not_found(path: str):
        raise HTTPException(
            status_code=404,
            detail=(
                f"No route for /{path}. Expected /repos/{owner}/{repo}/releases/latest"
            ),
        )

    return app


LEGACY_BOOTSTRAP_VERSION = "0.0.1"


def installer_version(exe_path: Path, version_file: Path | None = None) -> str | None:
    """The version recorded beside the installer (CI's ``version.json``), else None."""
    path = version_file or exe_path.with_name("version.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    version = data.get("version") if isinstance(data, dict) else None
    return str(version) if version else None


def advertised_version(
    exe_path: Path,
    *,
    requested: str | None = None,
    version_file: Path | None = None,
    legacy_bootstrap: bool = False,
) -> str:
    """The version to serve the installer as: its own. Never another, which is
    what made an updated install see the same build as newer again."""
    own = installer_version(exe_path, version_file)
    if own is None:
        if requested is None:
            raise SystemExit(
                f"No version.json beside {exe_path}: give --version, the version "
                "this installer reports (a CI build's version.json has it)"
            )
        own = requested
    elif requested is not None and Version(requested) != Version(own):
        raise SystemExit(
            f"--version {requested} is not this installer's version ({own}): "
            "serving it under another version makes the updated install see it "
            "as newer again"
        )
    if legacy_bootstrap:
        if Version(own) <= Version(LEGACY_BOOTSTRAP_VERSION):
            raise SystemExit(
                f"--legacy-bootstrap needs a build above {LEGACY_BOOTSTRAP_VERSION} "
                f"(this one is {own}), or the updated install would take it again"
            )
        return LEGACY_BOOTSTRAP_VERSION
    return own


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe", required=True, type=Path, help="Path to SoccerCamSetup.exe"
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Only when the installer has no version.json beside it: the version "
        "it reports. Refused if it differs from version.json.",
    )
    parser.add_argument(
        "--version-file",
        type=Path,
        default=None,
        help="The build's version.json (default: beside --exe)",
    )
    parser.add_argument(
        "--legacy-bootstrap",
        action="store_true",
        help="Advertise the build as v0.0.1, for an install from before dev "
        "builds carried their own version (it reports 0.0.0)",
    )
    parser.add_argument("--port", type=int, default=9876)
    parser.add_argument("--owner", default="mblakley")
    parser.add_argument("--repo", default="soccer-cam")
    parser.add_argument(
        "--tamper",
        action="store_true",
        help="Serve a bit-flipped copy of the .exe to exercise the digest-mismatch refusal",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    exe = args.exe.resolve()
    version = advertised_version(
        exe,
        requested=args.version,
        version_file=args.version_file,
        legacy_bootstrap=args.legacy_bootstrap,
    )
    app = build_app(
        exe,
        version,
        owner=args.owner,
        repo=args.repo,
        tamper=args.tamper,
    )
    logger.info(
        "Point the service at: http://127.0.0.1:%d/repos/%s/%s/releases/latest",
        args.port,
        args.owner,
        args.repo,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
