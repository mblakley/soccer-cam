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

import ast
import builtins
import io
import os
import re
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from build_ttt_config import write_build_config

_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE = _ROOT / "video_grouper"
SPEC = _PACKAGE / "installer" / "SoccerCam.spec"

_INFERENCE_STACK = ("onnxruntime", "cv2", "av")
_HEAVY_ML_LIBS = ("torch", "torchvision", "ultralytics", "scipy")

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


def _record_build():
    """Run SoccerCam.spec against a recording PyInstaller; return what it asked for."""
    analyses: list[SimpleNamespace] = []
    calls: dict[str, list] = {"EXE": [], "COLLECT": []}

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

    def collect_submodules(package):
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
            "MERGE": lambda *a, **k: None,
        }
        calls["PYZ"] = []
        exec(compile(SPEC.read_text(encoding="utf-8"), str(SPEC), "exec"), scope)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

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


@pytest.mark.parametrize("module", _HEAVY_ML_LIBS)
def test_both_bundles_exclude_heavy_ml_libs(build, module):
    assert module in build.service.kwargs["excludes"]
    assert module in build.tray.kwargs["excludes"]


# -- the seam-calibration toolkit ---------------------------------------------

_FIRMWARE = _ROOT / "reolink-firmware-patching"
# What ``web/stitch_calibration.py`` imports from ``vpe`` (``load_toolkit``) plus
# the local modules those pull in, by bundle-relative destination.
_TOOLKIT_MODULES = {
    "lut2d",
    "seam_echo",
    "seam_layers",
    "seam_metric",
    "seam_vertical",
    "stitch_apply",
}


def _bundled_toolkit(build) -> dict[str, Path]:
    """``dest dir -> {file name: source}`` for toolkit files in the service datas."""
    out: dict[str, Path] = {}
    for src, dest in build.service.datas:
        if Path(src).is_relative_to(_FIRMWARE):
            out[f"{dest}/{Path(src).name}".replace("\\", "/")] = Path(src)
    return out


def test_service_bundle_ships_the_seam_calibration_toolkit(build):
    """``/stitch`` finds its toolkit at ``<bundle root>/vpe``; without these files
    an installed service reports "calibration needs a source checkout"."""
    bundled = _bundled_toolkit(build)
    expected = {f"vpe/{name}.py" for name in _TOOLKIT_MODULES} | {"runtime/camsh.py"}
    assert set(bundled) == expected, sorted(set(bundled) ^ expected)
    assert all(path.is_file() for path in bundled.values())


def test_seam_calibration_bundle_is_closed_under_local_imports(build):
    """Every sibling module a bundled file imports must be bundled too, so a new
    ``import foo`` in the toolkit cannot silently break an installed service."""
    bundled = {Path(p).stem for p in _bundled_toolkit(build)}
    local = {p.stem for d in ("vpe", "runtime") for p in (_FIRMWARE / d).glob("*.py")}
    for path in _bundled_toolkit(build).values():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = {node.module.split(".")[0]}
            else:
                continue
            missing = (names & local) - bundled
            assert not missing, f"{path.name} imports {sorted(missing)}, not bundled"
        # ``importlib.import_module("camsh")`` is invisible to the walk above.
    assert "camsh" in bundled


def test_toolkit_stdlib_modules_are_named_for_pyinstaller(build):
    """The toolkit is loaded as data, so PyInstaller never reads its imports; the
    standard-library modules only it uses must be listed by hand."""
    hidden = set(build.service.kwargs["hiddenimports"])
    assert {"http.server", "socketserver", "urllib.request"} <= hidden


def test_dockerfile_copies_the_same_toolkit_files(build):
    """The image lays the files out beside ``video_grouper/`` the way a source
    checkout does, which is the first place ``_vpe_dir`` looks."""
    text = (_PACKAGE / "Dockerfile").read_text(encoding="utf-8")
    copied = set(
        re.findall(r"reolink-firmware-patching/((?:vpe|runtime)/\w+\.py)", text)
    )
    bundled = set(_bundled_toolkit(build))
    assert copied == bundled, sorted(copied ^ bundled)
