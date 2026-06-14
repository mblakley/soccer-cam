# YouTube Upload Setup

soccer-cam uploads to **your own** YouTube channel using **your own** Google Cloud
OAuth client (BYO). It's a one-time, ~5-minute setup; after that uploads are
hands-off. soccer-cam never uses a shared/third-party client — your credentials
stay on your machine and your daily API quota is yours alone.

## Prerequisites

1. A Google account with a YouTube channel
2. Access to the [Google Cloud Console](https://console.cloud.google.com/)

## Setup Instructions

### 1. Create a Google Cloud project

1. Open the [Google Cloud Console](https://console.cloud.google.com/).
2. Click the project dropdown (top bar) → **New Project**, name it (e.g. "soccer-cam"),
   **Create**, then select it.

### 2. Enable the YouTube Data API v3

1. **APIs & Services → Library**.
2. Search **YouTube Data API v3**, open it, click **Enable**.

### 3. Configure the OAuth consent screen — and PUBLISH it

1. **APIs & Services → OAuth consent screen**.
2. **User type: External** → Create.
3. Fill the required fields: **App name** (e.g. "soccer-cam"), **User support email**,
   **Developer contact email**. (No website, privacy policy, or domain is needed.)
4. **Scopes**: add the single scope `https://www.googleapis.com/auth/youtube`
   (this one broad scope covers upload, playlists, and read).
5. **Publish the app.** On the consent-screen page set **Publishing status → In production**
   (click **Publish app** and confirm).

   > **This step is important.** If you leave the app in **Testing**, Google expires your
   > login every **7 days** and you'll have to reconnect weekly. Publishing to *In production*
   > makes the connection effectively permanent.
   >
   > When you publish, Google may warn that the app "will need to be verified." **Ignore that
   > and publish anyway** — verification is only needed to remove the unverified-app warning
   > for *other* people. For your own channel it's unnecessary; you'll just click through a
   > one-time warning the first time you connect (see step 6).

### 4. Create the OAuth client ID (Desktop app)

1. **APIs & Services → Credentials → Create Credentials → OAuth client ID**.
2. **Application type: Desktop app**, give it a name, **Create**.
   (Desktop clients accept loopback redirects automatically — you do **not** need to add any
   "Authorized redirect URIs".)
3. **Download JSON** and rename it to `client_secret.json`.

### 5. Connect soccer-cam to YouTube

1. In soccer-cam, open the **dashboard** (or the setup wizard's **YouTube** step) and **upload
   your `client_secret.json`**. (It's stored at `<storage>/youtube/client_secret.json`.)
2. Click **Authorize with YouTube**.
3. Sign in with the Google account that owns your channel. If you see **"Google hasn't verified
   this app,"** click **Advanced → Go to … (unsafe)** — this is expected for your own
   unpublished-for-verification app and is safe.
4. You'll land back on the soccer-cam dashboard showing **Authorized**. Done — this is a
   one-time step; soccer-cam refreshes the token automatically from here on.

### 6. Enable uploads in config

```ini
[YOUTUBE]
enabled = true
privacy_status = unlisted

# Playlist configuration for processed videos
[youtube.playlist.processed]
# Format string. Variables: {my_team_name}, {opponent_team_name}, {location}
name_format = {my_team_name} 2013s
description = Processed videos for {my_team_name} 2013s team
privacy_status = unlisted

# Playlist configuration for raw videos
[youtube.playlist.raw]
name_format = {my_team_name} 2013s - Full Field
description = Raw full field videos for {my_team_name} 2013s team
privacy_status = unlisted
```

## Video Title and Playlist Features

### Video Title Format

Videos are automatically titled using the following format:
- `<my_team_name> vs <opponent_team_name> (<location>) MM-DD-YYYY`
- Raw videos have " raw" appended to the title

For example:
- Processed video: "FC United vs City Kickers (Home Field) 04-15-2023"
- Raw video: "FC United vs City Kickers (Home Field) 04-15-2023 raw"

The date is extracted from the video group directory name.

### Playlist Features

Videos are automatically added to playlists based on the configuration:

1. **Processed Videos**: Added to a playlist named according to the format in `youtube.playlist.processed.name_format`
   - Default: `{my_team_name} 2013s`

2. **Raw Videos**: Added to a playlist named according to the format in `youtube.playlist.raw.name_format`
   - Default: `{my_team_name} 2013s - Full Field`

If a playlist with the specified name doesn't exist, it will be created automatically.

You can customize the playlist naming format in the configuration UI under Settings > YouTube Upload Settings > Playlist Configuration.

## Troubleshooting

- **Your login keeps expiring (~weekly), or `invalid_grant: Token has been expired or revoked`**:
  your OAuth consent screen is still in **Testing**, which expires the token every 7 days. Set
  **Publishing status → In production** (Setup step 3.5), then reconnect once from the dashboard
  (**YouTube → Re-authenticate**).
- **`redirect_uri_mismatch`**: you created a **Web application** client instead of a **Desktop app**
  client. Delete it and create a **Desktop app** OAuth client (Setup step 4) — loopback redirects
  then work automatically, with no URIs to register.
- **`invalid_scope`**: the `https://www.googleapis.com/auth/youtube` scope isn't listed on your
  consent screen. Add it (Setup step 3.4); soccer-cam requests only this one scope.
- **"Google hasn't verified this app"**: expected for a BYO app — click **Advanced → Go to …
  (unsafe)** to continue. It's your own app uploading to your own channel.
- **`quota exceeded`**: the YouTube Data API allows ~6 uploads/day on the default quota (each upload
  costs ~1,600 of 10,000 daily units). Wait for the daily reset, or request a quota increase in your
  project.
- **Need to reconnect or switch channels**: dashboard → **YouTube → Re-authenticate** (or
  *Re-authorize a different account*).

For more information, see the [YouTube Data API documentation](https://developers.google.com/youtube/v3/docs).