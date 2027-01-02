"""
Version information for Soccer-Cam.
This file is automatically updated during the build process.
"""

VERSION = "0.4.2"
BUILD_NUMBER = "0"  # 0 for releases, commit count for dev builds

# Full version string including build number
FULL_VERSION = f"{VERSION}+{BUILD_NUMBER}"

# Aliases for common Python conventions
__version__ = VERSION
__version_full__ = FULL_VERSION

# Version info for Windows executables
VERSION_INFO = {
    "version": VERSION,
    "build_number": BUILD_NUMBER,
    "company_name": "Soccer-Cam",
    "file_description": "Soccer-Cam Service and Tray Agent",
    "internal_name": "SoccerCam",
    "legal_copyright": "Copyright (c) 2026",
    "original_filename": "SoccerCamService.exe",
    "product_name": "Soccer-Cam",
}


def app_version_string(version: str, build_number: str) -> str:
    """The version the updater compares: ``version`` for a release (build number
    "0"), else the SemVer pre-release ``{version}-dev.{build_number}``. The updater's
    ``packaging.Version`` reads that as the dev release of ``version``.

    Dev builds are stamped with the release they lead up to and their
    commit count, so two dev builds compare in commit order, each one sorts
    below the release it leads up to, and an install can tell the build it
    runs from the one it is offered.
    """
    build = str(build_number or "0").strip()
    if build in ("", "0"):
        return version
    return f"{version}-dev.{build}"


def get_version():
    """The version the updater compares (see ``app_version_string``)."""
    return app_version_string(VERSION, BUILD_NUMBER)


def get_full_version():
    """Get the full version string including build number."""
    return FULL_VERSION


def get_version_info():
    """Get the version info dictionary for Windows executables."""
    return VERSION_INFO
