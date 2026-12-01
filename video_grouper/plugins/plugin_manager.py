"""Plugin lifecycle manager: check availability, download, verify, cache, load.

Downloads per-user signed bundles from TTT, verifies the Ed25519 signature on
the manifest, extracts into a per-plugin cache directory, and imports the
plugin module via importlib. Re-verifies at load time so expired or tampered
manifests are refused even after the original download passed.

PLUGIN CONTRACT
---------------
A TTT premium plugin is a package whose ``plugin/__init__.py`` is expected to
call :func:`video_grouper.pipeline.register_step` or
:func:`video_grouper.inference.detector_registry.register_detector` at import
time. Signed plugins load after the built-in and community plugins.
"""

import hashlib
import importlib.util
import json
import logging
import shutil
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

from video_grouper.inference.detector_registry import (
    registering_plugin_detectors,
    remove_plugin_detectors,
)

from .plugin_verifier import (
    read_manifest_expires_at,
    verify_extracted_plugin,
    verify_plugin_bundle,
)

logger = logging.getLogger(__name__)

# This directory shares the cache root but belongs to CommunityPluginLoader.
_COMMUNITY_DIR = "community"


class PluginManager:
    """Manages the full plugin lifecycle: fetch, verify, cache, load."""

    def __init__(
        self,
        entitlements,
        storage_path: Path,
        public_keys: list[str],
        refresh_headroom_days: int = 7,
    ):
        self.entitlements = entitlements
        self.plugins_dir = storage_path / "plugins"
        self.public_keys = list(public_keys)
        self.refresh_headroom = timedelta(days=refresh_headroom_days)
        self._loaded_plugins: dict = {}

    # ------------------------------------------------------------------
    # Sync
    # ------------------------------------------------------------------

    def sync_plugins(self) -> None:
        """Fetch available plugins, download new or soon-to-expire ones, drop stale ones."""
        available = self._listed_plugins()
        if available is None:
            return

        available_keys = {p["key"] for p in available}

        for plugin_info in available:
            key = plugin_info["key"]
            version = plugin_info.get("version", "0.0.0")
            local_version = self._get_local_version(key)
            needs_refresh = self._manifest_needs_refresh(key)

            if local_version == version and not needs_refresh:
                logger.debug("Plugin %s is up to date (v%s)", key, version)
                continue

            reason = (
                f"version {local_version or 'none'} -> {version}"
                if local_version != version
                else "manifest approaching expiry"
            )
            logger.info("Refreshing plugin %s (%s)", key, reason)
            self._download_and_install(key)

        # Remove plugins no longer listed
        for plugin_dir in self._installed_plugin_dirs():
            if plugin_dir.name not in available_keys:
                logger.info("Removing plugin %s (no longer listed)", plugin_dir.name)
                self._unload(plugin_dir.name)
                shutil.rmtree(plugin_dir, ignore_errors=True)

    def _installed_plugin_dirs(self) -> list[Path]:
        if not self.plugins_dir.exists():
            return []
        return [
            path
            for path in self.plugins_dir.iterdir()
            if path.name.casefold() != _COMMUNITY_DIR and path.is_dir()
        ]

    def _listed_plugins(self) -> list[dict] | None:
        """The plugins this account is entitled to, or None when that can't be
        known right now -- in which case nothing is removed or unloaded."""
        from video_grouper.integrations.entitlements import EntitlementUnavailable

        try:
            available = self.entitlements.list_plugins()
        except EntitlementUnavailable as exc:
            logger.info("Plugins kept as they are: %s", exc)
            return None
        except Exception:
            logger.warning(
                "Failed to fetch available plugins; keeping current state",
                exc_info=True,
            )
            return None
        # Belt and braces: an empty list from a provider that isn't signed in
        # is "can't say", not "entitled to none".
        if (
            not available
            and self._installed_plugin_dirs()
            and not self.entitlements.available
        ):
            logger.warning(
                "Entitlements provider is not signed in and listed no plugins; "
                "keeping the installed ones"
            )
            return None
        listed = []
        for plugin in available:
            key = plugin["key"]
            if key.casefold() == _COMMUNITY_DIR:
                logger.warning("Ignoring signed plugin with reserved key %r", key)
                continue
            listed.append(plugin)
        return listed

    def _get_local_version(self, key: str) -> str | None:
        manifest_path = self.plugins_dir / key / "manifest.json"
        if not manifest_path.exists():
            return None
        try:
            return json.loads(manifest_path.read_bytes()).get("version")
        except Exception:
            return None

    def _manifest_needs_refresh(self, key: str) -> bool:
        manifest_path = self.plugins_dir / key / "manifest.json"
        expires_at = read_manifest_expires_at(manifest_path)
        if expires_at is None:
            # No manifest or unreadable — treat as needing download
            return True
        return (expires_at - datetime.now(UTC)) < self.refresh_headroom

    # ------------------------------------------------------------------
    # Download + verify + extract
    # ------------------------------------------------------------------

    def _download_and_install(self, key: str) -> bool:
        zip_path = self.plugins_dir / f"{key}.zip"
        plugin_dir = self.plugins_dir / key

        try:
            self.plugins_dir.mkdir(parents=True, exist_ok=True)
            self.entitlements.fetch_plugin(key, zip_path)

            user_id = self.entitlements.licensee()
            if not user_id:
                logger.warning("Cannot install plugin %s: no authenticated user", key)
                zip_path.unlink(missing_ok=True)
                return False

            if not verify_plugin_bundle(zip_path, self.public_keys, user_id):
                logger.warning("Plugin %s verification failed, not installing", key)
                zip_path.unlink(missing_ok=True)
                return False

            if plugin_dir.exists():
                self._unload(key)
                shutil.rmtree(plugin_dir)
            plugin_dir.mkdir(parents=True)

            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(plugin_dir)

            zip_path.unlink(missing_ok=True)
            logger.info("Plugin %s installed", key)
            return True

        except Exception:
            logger.exception("Failed to download/install plugin %s", key)
            zip_path.unlink(missing_ok=True)
            return False

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_plugins(self) -> None:
        """Load all cached plugin modules after re-verifying them on disk.

        Each plugin's package registers its steps or detector families at import
        time. Detector registrations are published only after a successful import.
        """
        plugin_dirs = self._installed_plugin_dirs()
        if not plugin_dirs:
            for key in list(self._loaded_plugins):
                self._unload(key)
            return

        from video_grouper.pipeline import list_steps

        user_id = self.entitlements.licensee()
        if not user_id:
            logger.warning("Cannot load plugins: no authenticated user")
            return

        found: set[str] = set()
        for plugin_dir in plugin_dirs:
            if not verify_extracted_plugin(plugin_dir, self.public_keys, user_id):
                logger.warning(
                    "Plugin %s did not pass on-disk verification, skipping",
                    plugin_dir.name,
                )
                self._unload(plugin_dir.name)
                continue

            plugin_module_dir = plugin_dir / "plugin"
            init_file = plugin_module_dir / "__init__.py"
            if not init_file.exists():
                logger.debug(
                    "Plugin %s has no plugin/__init__.py, skipping", plugin_dir.name
                )
                self._unload(plugin_dir.name)
                continue

            try:
                steps_before = set(list_steps())
                module = self._import_plugin(plugin_dir, init_file)
                self._loaded_plugins[plugin_dir.name] = module
                found.add(plugin_dir.name)
                added = sorted(set(list_steps()) - steps_before)
                logger.info(
                    "Loaded plugin: %s%s",
                    plugin_dir.name,
                    f" (added steps: {', '.join(added)})" if added else "",
                )

            except Exception:
                logger.exception("Failed to load plugin %s", plugin_dir.name)
                self._unload(plugin_dir.name)

        for key in self._loaded_plugins.keys() - found:
            self._unload(key)

    @staticmethod
    def _import_plugin(plugin_dir: Path, init_file: Path) -> ModuleType:
        """Give each verified bundle a lasting namespace for relative imports."""
        from video_grouper.pipeline import restoring_steps_on_import_failure

        owner_path = plugin_dir.absolute()
        digest = hashlib.sha256(str(owner_path).encode()).hexdigest()[:24]
        module_name = f"vg_signed_{digest}"
        spec = importlib.util.spec_from_file_location(module_name, init_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import the package in {plugin_dir.name}")
        PluginManager._clear_package_modules(module_name)
        # Keep the legacy top-level import name available during package init.
        saved_modules = {
            name: module
            for name, module in sys.modules.items()
            if name == "plugin" or name.startswith("plugin.")
        }
        for name in saved_modules:
            del sys.modules[name]
        str_path = str(plugin_dir)
        sys.path.insert(0, str_path)
        try:
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            sys.modules["plugin"] = module
            with (
                restoring_steps_on_import_failure(),
                registering_plugin_detectors(("signed", owner_path)),
            ):
                spec.loader.exec_module(module)
            return module
        except BaseException:
            PluginManager._clear_package_modules(module_name)
            raise
        finally:
            if str_path in sys.path:
                sys.path.remove(str_path)
            PluginManager._clear_package_modules("plugin")
            sys.modules.update(saved_modules)

    @staticmethod
    def _clear_package_modules(module_name: str) -> None:
        for name in list(sys.modules):
            if name == module_name or name.startswith(module_name + "."):
                del sys.modules[name]

    def _unload(self, key: str) -> None:
        module = self._loaded_plugins.pop(key, None)
        if module is not None:
            self._clear_package_modules(module.__name__)
        remove_plugin_detectors(("signed", (self.plugins_dir / key).absolute()))

    def get_loaded_plugins(self) -> dict:
        return dict(self._loaded_plugins)

    def check_entitlements(self) -> None:
        """Re-check available plugins and unload any no longer listed."""
        available = self._listed_plugins()
        if available is None:
            return
        available_keys = {p["key"] for p in available}
        for key in list(self._loaded_plugins.keys()):
            if key not in available_keys:
                logger.info("Plugin %s no longer listed, unloading", key)
                self._unload(key)
