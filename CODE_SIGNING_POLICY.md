# Code signing policy

**Status: not yet active.** Releases published so far are not code signed. This
page describes how signed releases are produced once signing is turned on.

Signing will use [Azure Artifact Signing](https://learn.microsoft.com/azure/artifact-signing/overview),
with a Public Trust certificate issued by Microsoft to the maintainer after
identity validation.

## Team roles

soccer-cam is maintained by one person.

| Role | Who | What it means |
|---|---|---|
| Committers and reviewers | Mark Blakley ([mblakley](https://github.com/mblakley)) | May change the source. Reviews every change proposed by anyone else, including automated dependency updates, before it is merged. |
| Approvers | Mark Blakley ([mblakley](https://github.com/mblakley)) | Approves each signed release build by hand, and administers the signing account in Azure. |

Everyone with one of these roles uses multi-factor authentication for GitHub and
for Azure.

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
- Signing happens in two steps, in this order: first the two executables and the
  uninstaller, then the installer that contains them. The job fails if any signed
  file does not carry a valid signature.
- Only builds of `v*` tags are signed. The signing job runs in a GitHub environment
  that accepts only `v*` tags and requires an approver: it does not start until an
  approver approves it by hand. Nothing is signed automatically.
- The signing job signs in to Azure with the short-lived OpenID Connect token GitHub
  issues to that environment; the Azure side trusts only that environment of this
  repository. No signing key or secret is stored in the repository, and the
  certificate's private key never leaves Microsoft's service.
- The signing steps use Microsoft's `azure/login` and `azure/artifact-signing-action`
  actions, pinned to commit SHAs. GitHub fetches every action a job uses when the job
  starts, so every Windows build depends on those actions being available even while
  signing is off. This is accepted: it is the same as for the other third-party actions
  the workflow already uses.

## Privacy

See the [privacy policy](PRIVACY.md) for every network connection the software
makes, including those it makes without being configured to.

## Reporting a problem

If you think a signed file breaks this policy, or you did not expect it to be
signed, open an [issue](https://github.com/mblakley/soccer-cam/issues). You can
also report suspected misuse of the certificate to Microsoft at
https://www.microsoft.com/wdsi/filesubmission.
