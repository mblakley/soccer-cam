#!/usr/bin/env python3
"""Stop the processes a previous E2E run started and left running.

Only the processes the run recorded (tests/e2e/test_pids.json), with their
descendants, and only while each PID still belongs to the process recorded.
Nothing is matched by name: other work on the machine can look the same.
"""

import logging
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from tests.e2e.owned_processes import OwnedProcesses  # noqa: E402

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stopped = OwnedProcesses(project_root / "tests/e2e/test_pids.json").stop_all()
    logger.info(f"Stopped {stopped} process(es) left by an E2E run")
    lock_file = Path(__file__).parent / "tray_agent.lock"
    if lock_file.exists():
        lock_file.unlink()
        logger.info(f"Removed {lock_file}")


if __name__ == "__main__":
    main()
