"""Guard the PyInstaller spec that actually ships.

The release workflow (``.github/workflows/build-windows-service.yml``) and
``build-installer.ps1`` both build ``video_grouper/installer/SoccerCam.spec``;
the installer packages its ``dist/SoccerCam/`` output. These tests run that spec
file against a recording stand-in for PyInstaller (a real build takes minutes)
and assert on what it would bundle, so they fail on the file the installer
ships rather than on a copy of it.

Each guard exists because the thing it checks once shipped broken:

* the service must carry ``video_grouper/web/static`` or the dashboard never
  starts ("Directory ... web/static does not exist");
* the seam-calibration page loads a toolkit from outside the package, and
  answered 503 to everything on an install that did not carry it;
* modules the runtime finds by scanning a package (``pkgutil``) are never
  imported statically, so PyInstaller's import graph cannot see them and the spec
  has to collect them by name, or the frozen service exits at startup.
"""

from __future__ import annotations

import builtins
import importlib.machinery
import importlib.util
import io
import os
import re
import runpy
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from build_ttt_config import write_build_config
from video_grouper.pipeline import self_check

_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE = _ROOT / "video_grouper"
SPEC = _PACKAGE / "installer" / "SoccerCam.spec"

_INFERENCE_STACK = ("onnxruntime", "cv2", "av", "scipy")
_HEAVY_ML_LIBS = ("torch", "torchvision", "ultralytics")

# Every place the runtime discovers modules by scanning a package. Adding one
# means the spec must collect what it finds: extend ``test_*_collected`` below
# and ``SoccerCam.spec``, then add the file here.
_DISCOVERY_SITES = {
    "video_grouper/integrations/registry.py",
    "video_grouper/schedule/base.py",
}


def _module_names(package_dir: Path) -> set[str]:
    """Dotted names of ``package_dir`` and every module beneath it, from disk."""
    base = package_dir.relative_to(_ROOT).parts
    names = set()
    for path in package_dir.rglob("*.py"):
        parts = (*base, *path.relative_to(package_dir).parts)
        parts = parts[:-1] if path.name == "__init__.py" else parts
        names.add(".".join(p.removesuffix(".py") for p in parts))
    return names


def _compiled_scipy_modules() -> list[str]:
    """Names of the installed SciPy's extension modules, tests included."""
    root = Path(importlib.util.find_spec("scipy").origin).parent
    return sorted(
        ".".join(
            ("scipy", *path.relative_to(root).parent.parts, path.name.split(".")[0])
        )
        for path in root.rglob("*")
        if path.name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
    )


def _record_build(platform: str = "win32"):
    """Run SoccerCam.spec against a recording PyInstaller; return what it asked for."""
    # The DirectML runtime is fetched only for real builds.
    os.environ.setdefault("SOCCERCAM_ALLOW_NO_DIRECTML", "1")
    analyses: list[SimpleNamespace] = []
    calls: dict[str, list] = {"EXE": [], "COLLECT": [], "BUNDLE": []}

    def analysis(scripts, **kwargs):
        record = SimpleNamespace(
            scripts=scripts, binaries=[], datas=kwargs.get("datas", []), kwargs=kwargs
        )
        record.pure = []
        analyses.append(record)
        return record

    def recorder(kind):
        def record(*args, **kwargs):
            calls[kind].append((args, kwargs))
            return SimpleNamespace(args=args, kwargs=kwargs)

        return record

    def collect_submodules(package, filter=lambda name: True):
        if package == "scipy":
            return [name for name in _compiled_scipy_modules() if filter(name)]
        return sorted(_module_names(_ROOT.joinpath(*package.split("."))))

    real_open = builtins.open

    def open_without_writing(file, mode="r", *args, **kwargs):
        # The spec writes two version-resource files into video_grouper/build.
        if any(flag in mode for flag in "wax"):
            return io.StringIO()
        return real_open(file, mode, *args, **kwargs)

    hooks = types.ModuleType("PyInstaller.utils.hooks")
    hooks.collect_submodules = collect_submodules
    saved = {
        name: sys.modules.get(name)
        for name in ("PyInstaller", "PyInstaller.utils", "PyInstaller.utils.hooks")
    }
    sys.modules["PyInstaller"] = types.ModuleType("PyInstaller")
    sys.modules["PyInstaller.utils"] = types.ModuleType("PyInstaller.utils")
    sys.modules["PyInstaller.utils.hooks"] = hooks
    try:
        scope = {
            "__builtins__": {**vars(builtins), "open": open_without_writing},
            "__file__": str(SPEC),
            "SPEC": str(SPEC),
            "Analysis": analysis,
            "PYZ": recorder("PYZ"),
            "EXE": recorder("EXE"),
            "COLLECT": recorder("COLLECT"),
            "BUNDLE": recorder("BUNDLE"),
            "MERGE": lambda *a, **k: None,
        }
        calls["PYZ"] = []
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "platform", platform)
            exec(compile(SPEC.read_text(encoding="utf-8"), str(SPEC), "exec"), scope)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    if platform == "darwin":
        (app,) = analyses
        return SimpleNamespace(app=app, calls=calls)
    assert len(analyses) == 2, "SoccerCam.spec should analyse the service and the tray"
    service, tray = analyses
    return SimpleNamespace(service=service, tray=tray, calls=calls)


@pytest.fixture(scope="module")
def build():
    return _record_build()


@pytest.mark.parametrize("configured", [True, False])
def test_service_bundles_the_generated_ttt_url_if_present(monkeypatch, configured):
    config_path = _PACKAGE / "utils" / "_ttt_config.py"
    original_isfile = os.path.isfile

    def isfile(path):
        if Path(path) == config_path:
            return configured
        return original_isfile(path)

    monkeypatch.setattr(os.path, "isfile", isfile)
    imports = _record_build().service.kwargs["hiddenimports"]
    assert ("video_grouper.utils._ttt_config" in imports) is configured


def test_build_config_preserves_the_url_and_resets_an_unset_override(tmp_path):
    config = tmp_path / "_ttt_config.py"
    url = "https://test.example/proxy's-prefix"
    write_build_config(config, f" {url}/ ")
    assert runpy.run_path(str(config))["TTT_API_BASE_URL"] == url

    write_build_config(config, "")
    assert runpy.run_path(str(config))["TTT_API_BASE_URL"] == ""


@pytest.mark.parametrize(
    "url",
    [
        "https://username:test-secret@test.example",
        "https://test.example?token=test-secret",
        "https://test.example#test-secret",
        "http://test.example",
    ],
)
def test_build_config_refuses_embedded_credentials_without_printing_the_value(
    tmp_path, url
):
    config = tmp_path / "_ttt_config.py"
    with pytest.raises(
        ValueError, match="without credentials, query or fragment"
    ) as error:
        write_build_config(config, url)
    assert url not in str(error.value)
    assert not config.exists()


@pytest.mark.parametrize(
    "endpoint", ["http://localhost:6789", "http://127.0.0.1", "http://[::1]"]
)
def test_build_config_allows_http_for_local_development(tmp_path, endpoint):
    config = tmp_path / "_ttt_config.py"
    assert write_build_config(config, endpoint) == endpoint


def test_the_build_paths_all_use_the_shipping_spec():
    """CI and the local installer build must name the spec these tests read."""
    workflow = (_ROOT / ".github/workflows/build-windows-service.yml").read_text(
        encoding="utf-8"
    )
    script = (_ROOT / "build-installer.ps1").read_text(encoding="utf-8")
    assert "video_grouper/installer/SoccerCam.spec" in workflow
    assert "video_grouper\\installer\\SoccerCam.spec" in script


def test_no_other_spec_files_exist():
    """A spec nothing builds drifts: the root-level per-target specs did, and
    the guards that read them kept passing while the shipping spec broke."""
    stray = sorted(
        str(p.relative_to(_ROOT))
        for p in [*_ROOT.glob("*.spec"), *(_PACKAGE / "installer").glob("*.spec")]
        if p != SPEC
    )
    assert not stray, f"specs that nothing builds: {stray}"


def test_entry_points_and_bundle_name_match_the_installer(build):
    (service_main,) = build.service.scripts
    (tray_main,) = build.tray.scripts
    assert Path(service_main) == _PACKAGE / "service" / "main.py"
    assert Path(tray_main) == _PACKAGE / "tray" / "main.py"
    exe_names = {kwargs["name"] for _, kwargs in build.calls["EXE"]}
    assert exe_names == {"SoccerCamService", "SoccerCamTray"}
    (collect,) = build.calls["COLLECT"]
    assert collect[1]["name"] == "SoccerCam"
    nsi = (_PACKAGE / "installer" / "installer.nsi").read_text(encoding="utf-8")
    assert r'File /r "..\dist\SoccerCam\*"' in nsi


def test_the_mac_app_carries_what_the_windows_service_does(build):
    mac = _record_build("darwin")
    (main,) = mac.app.scripts
    assert Path(main) == _PACKAGE / "mac" / "main.py"
    assert set(mac.app.datas) >= set(build.service.datas)
    assert mac.app.kwargs["hiddenimports"] == build.service.kwargs["hiddenimports"]
    assert mac.app.kwargs["excludes"] == build.service.kwargs["excludes"]
    ((_, app),) = mac.calls["BUNDLE"]
    assert app["name"] == "Soccer-Cam.app"
    # Without this text macOS does not let the app reach the camera.
    assert app["info_plist"]["NSLocalNetworkUsageDescription"]


def test_service_bundle_ships_web_static_dir(build):
    """The service serves the web UI, which mounts ``video_grouper/web/static``.

    PyInstaller bundles only Python modules unless told otherwise, so a build
    without this ``datas`` entry installs a service whose dashboard never
    starts. Unit tests run from source, where the directory always exists.
    """
    from video_grouper.web import chrome

    assert (
        chrome.STATIC_DIR.is_dir() and (chrome.STATIC_DIR / "soccer-cam.css").is_file()
    )
    datas = {(Path(src), Path(dest)) for src, dest in build.service.datas}
    assert (chrome.STATIC_DIR, Path("video_grouper/web/static")) in datas, datas


def test_discovery_sites_are_known():
    """If new code scans a package for modules, the spec has to collect them."""
    found = {
        path.relative_to(_ROOT).as_posix()
        for path in _PACKAGE.rglob("*.py")
        if "dist" not in path.relative_to(_PACKAGE).parts[:1]
        and "build" not in path.relative_to(_PACKAGE).parts[:1]
        and re.search(
            r"pkgutil\.(iter_modules|walk_packages)", path.read_text(encoding="utf-8")
        )
    }
    assert found == _DISCOVERY_SITES, (
        "a module is now discovered by scanning a package at runtime (or one "
        "stopped); make sure SoccerCam.spec collects what it finds and update "
        f"_DISCOVERY_SITES. found={sorted(found)}"
    )


def test_integration_port_sources_collected(build):
    """Ports pick their implementation by scanning ``<port>/sources`` at runtime
    (``integrations/registry.py``); nothing imports those modules statically."""
    wanted = {
        name
        for sources in (_PACKAGE / "integrations").glob("*/sources")
        for name in _module_names(sources)
    }
    assert any(name.endswith(".sources.ttt") for name in wanted)
    missing = wanted - set(build.service.kwargs["hiddenimports"])
    assert not missing, f"service bundle would not contain {sorted(missing)}"


def test_schedule_sources_collected(build):
    """Schedule sources are found by scanning ``schedule/sources``
    (``schedule/base.py``); only the TTT one is also imported statically."""
    wanted = _module_names(_PACKAGE / "schedule" / "sources")
    assert "video_grouper.schedule.sources.calendar" in wanted
    missing = wanted - set(build.service.kwargs["hiddenimports"])
    assert not missing, f"service bundle would not contain {sorted(missing)}"


@pytest.mark.parametrize("module", _INFERENCE_STACK)
def test_tray_spec_excludes_inference_stack(build, module):
    """The tray drives only the autocam GUI step and must stay light."""
    assert module in build.tray.kwargs["excludes"]


@pytest.mark.parametrize("module", _INFERENCE_STACK)
def test_service_spec_retains_inference_stack(build, module):
    """The service runs detect/render in Session 0."""
    assert module not in build.service.kwargs["excludes"]


def test_service_bundles_every_scipy_module_the_clip_framer_loads():
    """SciPy's compiled modules import each other from C, which PyInstaller cannot
    see. The service shipped without ``scipy._cyutility`` and every tracked game
    failed at ball_select, where the clip framer is imported."""
    script = (
        "import sys; import video_grouper.inference.experiment_framer; "
        "from scipy.optimize import least_squares; "
        "print(*sorted(m for m in sys.modules if m.startswith('scipy.') and "
        "str(getattr(sys.modules[m], '__file__', '')).endswith(('.pyd', '.so'))))"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    # Some extension modules register submodules of their own, with no file.
    loaded = set(done.stdout.split()) & set(_compiled_scipy_modules())
    assert "scipy._cyutility" in loaded
    collected = set(_record_build().service.kwargs["hiddenimports"])
    assert loaded <= collected, sorted(loaded - collected)
    assert not {m for m in collected if m.startswith("scipy.") and ".tests" in m}


def test_the_build_tracks_a_clip_with_the_built_program():
    workflow = (_ROOT / ".github/workflows/build-windows-service.yml").read_text(
        encoding="utf-8"
    )
    assert workflow.index("Build service + tray executables") < workflow.index(
        self_check.CHECK_ARG
    )


@pytest.mark.parametrize("module", _HEAVY_ML_LIBS)
def test_both_bundles_exclude_heavy_ml_libs(build, module):
    assert module in build.service.kwargs["excludes"]
    assert module in build.tray.kwargs["excludes"]


# -- the seam-calibration toolkit ---------------------------------------------

#: What ``web/stitch_calibration.py`` imports by name (``load_toolkit``).
_TOOLKIT_MODULES = {
    "video_grouper.stitch.camera_api",
    "video_grouper.stitch.seam_echo",
    "video_grouper.stitch.seam_layers",
    "video_grouper.stitch.seam_metric",
    "video_grouper.stitch.seam_vertical",
}


def test_service_bundle_names_the_seam_toolkit_modules(build):
    """``/stitch`` imports its toolkit with ``importlib``, which PyInstaller
    cannot see, so the modules must be listed as hidden imports."""
    hidden = set(build.service.kwargs["hiddenimports"])
    assert _TOOLKIT_MODULES <= hidden, sorted(_TOOLKIT_MODULES - hidden)


def test_service_bundle_has_the_stdlib_the_camera_addon_imports(build):
    """The add-on is loaded from a checkout outside the bundle, so what it
    imports is invisible to PyInstaller. Its HTTP capture server and camera
    requests must still import in the installed service."""
    hidden = set(build.service.kwargs["hiddenimports"])
    needed = {"http.server", "socketserver", "urllib.request", "socket"}
    assert needed <= hidden, sorted(needed - hidden)


def test_no_bundle_carries_the_camera_addon(build):
    """The camera add-on (root-shell access to custom firmware) is never
    installed: none of its modules goes into either bundle."""
    addon = {"stitch_apply", "seam_capture", "camsh"}
    for analysis in (build.service, build.tray):
        names = {Path(src).stem for src, _ in analysis.datas}
        hidden = {
            m.rsplit(".", 1)[-1] for m in analysis.kwargs.get("hiddenimports", [])
        }
        assert not (names | hidden) & addon


def test_dockerfile_copies_no_camera_addon():
    text = (_PACKAGE / "Dockerfile").read_text(encoding="utf-8")
    for name in ("stitch_apply", "seam_capture", "camsh"):
        assert name not in text
