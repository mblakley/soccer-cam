"""Loader for community (unsigned, local) pipeline plugins.

A community plugin is a Python *package* (a sub-directory of the community
plugins dir containing ``__init__.py``) whose top-level import calls
:func:`video_grouper.pipeline.register_step` or
:func:`video_grouper.inference.detector_registry.register_detector`.
Loading the package makes its steps and detector families available by name.

Trust: community plugins are the user's OWN local code, run in-process with the
orchestrator's full privileges, and are strictly **opt-in** — nothing loads
unless ``[PIPELINE].community_plugins_enabled`` is set. Enabling them is
equivalent to running arbitrary local Python.

Each plugin is imported under a UNIQUE namespaced synthetic module name
(``vg_community_<dirname>``) via :func:`importlib.util.spec_from_file_location`
so any number of community plugins can coexist — unlike the premium loader's
single hardcoded ``"plugin"`` module name + ``sys.path`` dance. This loader
NEVER mutates ``sys.path``. Stdlib-only imports so the lightweight tray bundle
can use it.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType

from video_grouper.inference.detector_registry import (
    registering_plugin_detectors,
    remove_plugin_detectors,
)

logger = logging.getLogger(__name__)


class CommunityPluginLoader:
    """Load unsigned, local community plugins from *plugins_dir*.

    Community plugins run unsigned, in-process, with the orchestrator's full
    privileges, and are opt-in (gated on
    ``[PIPELINE].community_plugins_enabled``). See the module docstring for the
    full trust model.
    """

    def __init__(self, plugins_dir: Path):
        self.plugins_dir = Path(plugins_dir)
        self._loaded: dict[str, ModuleType] = {}

    def load_plugins(self) -> None:
        """Import every community plugin package under ``plugins_dir``.

        For each immediate sub-directory containing an ``__init__.py``, load it
        under the synthetic module name ``vg_community_<dirname>`` and execute
        it so its registration calls run. A failure in one plugin is logged and
        skipped, with its detector registrations and partial module cleaned up.
        ``sys.path`` is never mutated.
        """
        if not self.plugins_dir.is_dir():
            logger.debug(
                "Community plugins dir %s does not exist; nothing to load",
                self.plugins_dir,
            )
            for name in list(self._loaded):
                self._unload(name)
            return

        found: set[str] = set()
        for entry in sorted(self.plugins_dir.iterdir()):
            if not entry.is_dir():
                # Loose files are not packages — ignore.
                continue
            init_file = entry / "__init__.py"
            if not init_file.is_file():
                logger.debug(
                    "Community plugin candidate %s has no __init__.py; ignoring",
                    entry.name,
                )
                continue
            found.add(entry.name)
            self._load_one(entry, init_file)
        for name in self._loaded.keys() - found:
            self._unload(name)

    @staticmethod
    def _clear_package_modules(module_name: str) -> None:
        for name in list(sys.modules):
            if name == module_name or name.startswith(module_name + "."):
                del sys.modules[name]

    def _unload(self, name: str) -> None:
        self._loaded.pop(name, None)
        remove_plugin_detectors(("community", (self.plugins_dir / name).absolute()))
        self._clear_package_modules(f"vg_community_{name}")

    def _load_one(self, entry: Path, init_file: Path) -> None:
        from video_grouper.pipeline import restoring_steps_on_import_failure

        module_name = f"vg_community_{entry.name}"
        try:
            spec = importlib.util.spec_from_file_location(
                module_name,
                init_file,
                submodule_search_locations=[str(entry)],
            )
            if spec is None or spec.loader is None:
                logger.warning(
                    "Could not build import spec for community plugin %s; skipping",
                    entry.name,
                )
                self._unload(entry.name)
                return
            module = importlib.util.module_from_spec(spec)
            self._clear_package_modules(module_name)
            # Register before exec so intra-package relative imports resolve.
            sys.modules[module_name] = module
            with (
                restoring_steps_on_import_failure(),
                registering_plugin_detectors(("community", entry.absolute())),
            ):
                spec.loader.exec_module(module)
        except Exception:
            logger.warning(
                "Failed to load community plugin %s; skipping",
                entry.name,
                exc_info=True,
            )
            self._unload(entry.name)
            return

        self._loaded[entry.name] = module
        logger.info("Loaded community plugin: %s", entry.name)

    def get_loaded(self) -> dict[str, ModuleType]:
        """Return a copy of the ``{dir_name: module}`` map of loaded plugins."""
        return dict(self._loaded)
