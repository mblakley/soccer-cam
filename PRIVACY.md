# Privacy policy

*Last updated: 2026-12-28*

soccer-cam runs on your own computer. The project operates no analytics, usage
statistics or crash reporting, and your recordings, configuration and logs stay
on your machine unless a connection described below sends them somewhere.

## Updates

Checking for updates is the only connection to the internet that soccer-cam
makes before you set anything up, and it is your choice. The Windows installer asks for that choice before it
installs anything, with neither answer preselected. In `config.ini` the
setting is `auto_update` under `[APP]`, also shown on the dashboard's Settings
page.

| Setting | What happens | Where it goes | What is sent |
|---|---|---|---|
| `auto_update = true` | At startup and then hourly, the service asks for the latest release. In the Windows app, when a newer one exists, it downloads the installer and installs it once no work is running. | `api.github.com` and GitHub's release download servers ([GitHub privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement)) | Your IP address and ordinary request headers. No account, identifier or file. |
| `auto_update = false` | No check is made. A check runs only when you press **Check for updates now** on the dashboard; in the Windows app a newer release is then downloaded and waits for you to install it. | The same, only when you ask. | The same. |

Installs that skip that question, such as the Mac app, Docker, a source checkout or a
silent (`/S`) Windows install, start with `auto_update = true` until you change
it. The Mac app and Docker and source installs, on any system, only check: a newer
release is reported on the dashboard and nothing is downloaded; update those by
downloading the new app, or by pulling a new image or checkout.

## What runs on its own

The Windows installer installs a Windows service, `SoccerCamService`, that
starts with Windows, and a logon task, `SoccerCamTrayLaunch`, that starts the
tray icon when someone signs in. A second service, `SoccerCamUpdater`, runs only
while an update is downloaded or installed. The installer says so before it
installs. Uninstalling removes all three.

`SoccerCamService` runs under a Windows account of its own that can use only the
folders it was given, not as an administrator. `SoccerCamUpdater` has full rights,
because installing a program needs them.

The Mac app installs no service. While it is open it runs its background work
itself, as the person who opened it. It opens at login through one file,
`~/Library/LaunchAgents/io.github.mblakley.soccer-cam.plist`, which **Open at
login** in its menu adds and removes.

## Things soccer-cam turns off

- **Web fonts.** The dashboard's fonts are served by soccer-cam itself. Opening
  a page makes no request to a font service.
- **ONNX Runtime telemetry.** The official ONNX Runtime builds that run the
  detection models can write trace events through Windows' own tracing system,
  which ONNX Runtime documents as on by default. soccer-cam turns these events
  off when it starts and before it loads any model.

## Your local network

soccer-cam talks to your cameras over your own network. During setup, if you ask
it to find cameras, it sends discovery requests to devices on that network.

## Services you can turn on

Each of these is off until you set it up. When it is on, the data listed goes to
that service under its own privacy policy.

| Service | What is sent |
|---|---|
| **YouTube** ([Google privacy policy](https://policies.google.com/privacy), [YouTube terms](https://www.youtube.com/t/terms)) | Your sign-in, the videos you upload, and their titles, descriptions and playlists. If you use the guided quota setup, requests to Google Cloud on your behalf. |
| **Google Drive** ([Google privacy policy](https://policies.google.com/privacy)) | Video clips uploaded to fulfil clip requests. |
| **NTFY**, `ntfy.sh` or the server you choose ([ntfy privacy policy](https://docs.ntfy.sh/privacy/)) | Notification messages about your games, including still frames from your recordings, and your replies. Anyone who knows the topic name can read it. |
| **TeamSnap** ([privacy policy](https://www.teamsnap.com/privacy-policy)) | Your TeamSnap authorization, and requests for team schedules. |
| **PlayMetrics** ([privacy policy](https://app.playmetrics.com/privacy-policy)) | Your PlayMetrics user name and password, through Google's sign-in service, and requests for team calendars. |
| **Calendar feeds** | Requests to the feed address you enter. |
| **Processing pipeline**, field and ball detection ([GitHub privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement)) | The first time either step runs with no other model set, its public model is downloaded once from this project's GitHub releases and checked against a pinned SHA-256: your IP address and ordinary request headers. |
| **Hosted account service** (optional sign-in) | Your sign-in; information about this computer, its cameras, recordings and processing progress, including links to published videos; and requests for work, models and plugins. Plugins it provides are downloaded and run on your computer. That service's own privacy policy applies to what you send it. |
| **Moment tagging and multi-computer processing** | Data exchanged with the server or computer whose address you enter. |

Other software you choose to run alongside soccer-cam, including an external
video processing application or plugins you add yourself, has its own behaviour
and policies.

## Removing your data

Uninstalling removes the program. Your configuration and recordings stay on your
computer until you delete them. For data held by a service listed above, use
that service's own controls.

## Questions

Open an [issue](https://github.com/mblakley/soccer-cam/issues).
