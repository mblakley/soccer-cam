"""Pages wait in place while Soccer-Cam restarts."""

import json
import re
import shutil
import subprocess

import pytest

from video_grouper.web import chrome

# A page with a server that is gone for the first DOWN questions after the start.
_HARNESS = """
const seen = [], on = {}, ticks = [];
let down = DOWN;
globalThis.location = { search: SEARCH, pathname: "/config", origin: "http://x",
  reload() { seen.push("reload"); }, set href(to) { seen.push("go " + to); } };
const element = () => ({ children: [], setAttribute() {}, append(e) { this.children.push(e); this.firstChild = e; },
  remove() { seen.push("gone"); }, set textContent(t) { seen.push("say " + t); } });
globalThis.document = { createElement: element, body: element(),
  addEventListener(kind, what) { on[kind] = what; } };
globalThis.fetch = async () => { if (down-- > 0) throw new TypeError("refused"); };
globalThis.setTimeout = (f, ms) => { if (ms === 2000) setImmediate(f); };
globalThis.clearTimeout = () => {};
globalThis.setInterval = (f, ms) => ticks.push([f, ms]);
SCRIPT
const link = { origin: "http://x", pathname: "/", search: "", hash: "", href: "/", target: "" };
const form = { requestSubmit() { seen.push("sent"); on.submit(event); } };
const event = { button: 0, target: form, prevented: 0, preventDefault() { this.prevented++; } };
(async () => {
  DO
  await new Promise((done) => setImmediate(() => setImmediate(() => setImmediate(done))));
  console.log(JSON.stringify({ seen, every: ticks.map((t) => t[1]), prevented: event.prevented }));
})();
"""
_CLICK = "event.target = { closest: () => link }; await on.click(event);"
_SUBMIT = "await on.submit(event);"
_TICK = "await ticks[0][0]();"


def _run(do: str, *, down: int, every: int = 0, search: str = "") -> dict:
    script = re.sub("</?script>", "", chrome.away(every).split("<noscript>")[0])
    page = (
        _HARNESS.replace("DOWN", str(down))
        .replace("SEARCH", json.dumps(search))
        .replace("DO\n", do + "\n")
        .replace("SCRIPT", script)
    )
    done = subprocess.run(
        ["node", "-"], input=page, capture_output=True, text=True, check=True
    )
    return json.loads(done.stdout)


RESTARTING = "say Soccer-Cam is restarting. This page comes back by itself."
needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="node runs the page script"
)


@needs_node
def test_status_reloads_only_when_there_is_an_answer():
    up = _run(_TICK, down=0, every=10)
    assert (up["seen"], up["every"]) == (["reload"], [10000])
    gone = _run(_TICK, down=2, every=10)
    assert gone["seen"] == [RESTARTING, "reload", "gone"]


@needs_node
def test_after_a_save_the_page_waits_and_keeps_what_is_typed():
    page = _run(_TICK, down=2, search="?saved=1")
    assert page["every"] == [3000]
    assert page["seen"] == [RESTARTING, "gone"]  # no reload
    assert _run("", down=0)["every"] == []


@needs_node
def test_a_link_is_followed_when_there_is_an_answer():
    assert _run(_CLICK, down=0)["seen"] == ["go /"]
    assert _run(_CLICK, down=2)["seen"] == [RESTARTING, "go /", "gone"]


@needs_node
def test_a_form_is_sent_once_and_not_into_the_void():
    sent = _run(_SUBMIT, down=0)
    assert (sent["seen"], sent["prevented"]) == (["sent"], 1)
    assert _run(_SUBMIT, down=2)["seen"] == [RESTARTING, "gone"]


def test_without_scripts_status_still_reloads():
    assert '<noscript><meta http-equiv="refresh" content="10">' in chrome.away(10)
    assert "refresh" not in chrome.away()
