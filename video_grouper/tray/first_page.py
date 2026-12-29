"""Open the setup page once the service answers.

The tray starts seconds after the installer starts the service, whose first start
can take a minute or more (Windows scans every new file), so opening the browser at
once showed "unable to connect".
"""

import logging
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

logger = logging.getLogger(__name__)

_CLICK_ICON = (
    "click the Soccer-Cam icon in the menu bar"
    if sys.platform == "darwin"
    else "right-click the Soccer-Cam icon next to the clock"
)
_STILL_STARTING = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<title>Soccer-Cam is starting</title>
<body style="font: 18px/1.6 system-ui, sans-serif; max-width: 34em; margin: 15vh auto; padding: 0 1em">
<h1>Soccer-Cam is still starting</h1>
<p>Setup opens in a new tab by itself as soon as it is ready.</p>
<p>If nothing opens in a few minutes, {click_icon} and choose <strong>Restart Service</strong>, then try
<a href="{url}">the setup page</a>.</p>
</body>
</html>
"""


def answers(url: str) -> bool:
    """True when the service answers, whatever it says."""
    # No proxy: some computers send even local addresses to one.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        opener.open(url, timeout=5).close()
    except urllib.error.HTTPError:
        pass
    except OSError:
        return False
    return True


def open_when_ready(
    url: str,
    notice: Path,
    *,
    wait_seconds: float = 120,
    give_up_seconds: float = 3600,
    poll_seconds: float = 1,
) -> bool:
    """Open *url* in the browser once it answers. Blocks, so run it on a thread.

    After ``wait_seconds`` a page saying that Soccer-Cam is still starting (written
    to *notice*) is opened, and the real one follows when it answers.
    """
    started = time.monotonic()
    told = False
    while not answers(url):
        waited = time.monotonic() - started
        if waited > give_up_seconds:
            logger.error("%s did not answer in %.0f s", url, waited)
            return False
        if waited > wait_seconds and not told:
            told = True
            logger.warning("%s has not answered in %.0f s", url, waited)
            _open(_write_notice(notice, url))
        time.sleep(poll_seconds)
    logger.info("Opening %s after %.0f s", url, time.monotonic() - started)
    _open(url)
    return True


def _write_notice(notice: Path, url: str) -> str:
    try:
        notice.parent.mkdir(parents=True, exist_ok=True)
        notice.write_text(
            _STILL_STARTING.format(url=url, click_icon=_CLICK_ICON), encoding="utf-8"
        )
        return notice.resolve().as_uri()
    except OSError as exc:
        logger.warning("Could not write %s: %s", notice, exc)
        return url


def _open(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception as exc:
        logger.error("Could not open the browser: %s", exc)
