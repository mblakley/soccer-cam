# Privacy policy

*Last updated: 2026-12-03*

soccer-cam runs on your own computer. The project operates no analytics, usage
statistics or crash reporting, and your recordings, configuration and logs stay
on your machine unless a connection described below sends them somewhere.

## Connections made without any configuration

These happen on a fresh install.

| What | Where it goes | What is sent | How to control it |
|---|---|---|---|
| **Update check.** At startup and then hourly, the service asks for the latest release. When a newer one exists it downloads the installer and, by default, installs it once no work is running. | `api.github.com` and GitHub's release download servers ([GitHub privacy statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement)) | Your IP address and ordinary request headers. No account, identifier or file. | `auto_update = false` under `[APP]` in `config.ini` stops automatic installation. There is currently no setting that turns the check and download off. |
| **Web fonts.** Pages of the local dashboard load their fonts when you open them in a browser. | `fonts.googleapis.com` and `fonts.gstatic.com` ([Google Fonts privacy](https://fonts.google.com/faq#privacy)) | Your browser's IP address and ordinary request headers. | There is currently no setting. Without network access the pages use fonts already on your computer. |
| **ONNX Runtime platform telemetry (Windows).** The official ONNX Runtime builds that run the detection models write trace events through Windows' own tracing system, and ONNX Runtime documents this as on by default. | Microsoft, only as permitted by your Windows diagnostic data settings ([Microsoft privacy statement](https://privacy.microsoft.com/privacystatement)) | Runtime events about the library. soccer-cam adds no data to them. | Windows *Settings > Privacy & security > Diagnostics & feedback*. |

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
