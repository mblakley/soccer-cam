# Code signing policy

**Status: not yet active.** An application to the SignPath Foundation open source
program is being prepared. Releases published so far are not code signed. This
page describes how signed releases will be produced once the project is accepted.

Once the project is accepted: free code signing provided by
[SignPath.io](https://about.signpath.io), certificate by
[SignPath Foundation](https://signpath.org).

## Team roles

soccer-cam is maintained by one person.

| Role | Who | What it means |
|---|---|---|
| Committers and reviewers | Mark Blakley ([mblakley](https://github.com/mblakley)) | May change the source. Reviews every change proposed by anyone else, including automated dependency updates, before it is merged. |
| Approvers | Mark Blakley ([mblakley](https://github.com/mblakley)) | Approves each signing request by hand. |

Everyone with one of these roles uses multi-factor authentication for GitHub and
for SignPath.

## What gets signed

Only files built from this repository by its release workflow:

- `SoccerCamService.exe`
- `SoccerCamTray.exe`
- `uninstall.exe` (the uninstaller the installer places on disk)
- `SoccerCamSetup.exe` (the installer)

The installer also contains third-party open source components (the Python
runtime and packages, Qt, FFmpeg libraries, ONNX Runtime and others). They are
included as their projects publish them and are not signed with this project's
certificate. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## How releases are built

- A release is a `v*` tag on the repository.
- [`build-windows-service.yml`](.github/workflows/build-windows-service.yml)
  builds it from the tagged source on GitHub-hosted runners. No release binary is
  built or modified on a developer's machine.
- The workflow writes a small number of build-time settings from repository
  secrets into two generated Python files: the OAuth client ID and secret of the
  desktop application used for YouTube uploads, and the default address of the
  optional hosted account service.
- The installer is compiled with NSIS, downloaded from its official SourceForge
  release; the workflow pins the version and checks the download's SHA-256 before
  using it.
- No other build input comes from outside the repository and the public package
  indexes.
- Signing takes two requests, in this order: first the two executables and the
  uninstaller, then the installer that contains them.
- Each signing request waits for an approver. Nothing is signed automatically.
- The signing steps use SignPath's GitHub action, pinned to a commit SHA. GitHub fetches
  every action a job uses when the job starts, so every Windows build depends on that
  action being available even while signing is off. This is accepted: it is the same as
  for the other third-party actions the workflow already uses.

## Privacy

See the [privacy policy](PRIVACY.md) for every network connection the software
makes, including those it makes without being configured to.

## Reporting a problem

If you think a signed file breaks this policy, or you did not expect it to be
signed, open an [issue](https://github.com/mblakley/soccer-cam/issues). You can
also report it to SignPath at support@signpath.io.
