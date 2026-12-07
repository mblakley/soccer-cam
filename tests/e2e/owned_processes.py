"""The processes an e2e run started, and only those, so teardown never stops anything else.

The machine running the e2e test may be running other work whose command line looks
the same (a GPU job importing ``video_grouper``, an installed service, another
checkout's tray), so a process is never matched by name or command line. Each
process the run starts is recorded with its creation time; its descendants are
added while the run watches it (AutoCam's GUI is a grandchild, and a child whose
parent exits drops out of the tree). Teardown stops exactly those, and only while
the PID still belongs to the same process: a PID reused by another process has a
different creation time.

The record is a JSON file, so a run that died without tearing down can be cleaned
up by the next one.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import psutil

logger = logging.getLogger(__name__)


class OwnedProcesses:
    def __init__(self, record_path: Path):
        self.record_path = record_path

    def _load(self) -> dict[str, float]:
        try:
            data = json.loads(self.record_path.read_text())
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        # Older runs wrote {name: pid}; without a creation time nothing proves
        # the PID is still theirs, so those entries are not trusted.
        return {
            pid: created
            for pid, created in data.items()
            if pid.isdigit() and isinstance(created, int | float)
        }

    def _save(self, owned: dict[str, float]) -> None:
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        self.record_path.write_text(json.dumps(owned, indent=2))

    def add(self, pid: int) -> None:
        """Record a process this run started, with everything it has started so far."""
        owned = self._load()
        try:
            root = psutil.Process(pid)
            for proc in [root, *root.children(recursive=True)]:
                owned[str(proc.pid)] = proc.create_time()
        except psutil.Error:
            return
        self._save(owned)

    def add_descendants(self) -> None:
        """Record what the recorded processes have started since they were recorded."""
        owned = self._load()
        found = dict(owned)
        for proc in self._alive(owned):
            try:
                for child in proc.children(recursive=True):
                    found[str(child.pid)] = child.create_time()
            except psutil.Error:
                continue
        if found != owned:
            self._save(found)

    @staticmethod
    def _alive(owned: dict[str, float]) -> list[psutil.Process]:
        alive = []
        for pid, created in owned.items():
            try:
                proc = psutil.Process(int(pid))
                if abs(proc.create_time() - created) < 0.01:
                    alive.append(proc)
            except psutil.Error:
                continue
        return alive

    def stop_all(self, timeout: float = 5.0) -> int:
        """Stop every recorded process that is still the one recorded; forget them all.

        Returns how many were still running."""
        self.add_descendants()
        procs = self._alive(self._load())
        for proc in procs:
            try:
                logger.info("Stopping owned process %s (%s)", proc.pid, proc.name())
                proc.terminate()
            except psutil.Error:
                pass
        _, still_running = psutil.wait_procs(procs, timeout=timeout)
        for proc in still_running:
            try:
                proc.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(still_running, timeout=timeout)
        self.record_path.unlink(missing_ok=True)
        return len(procs)
