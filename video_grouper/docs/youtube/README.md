# YouTube Upload Setup

This document explains how to set up YouTube API credentials for automatic video uploads.

## Prerequisites

1. A Google account with a YouTube channel
2. Access to the [Google Cloud Console](https://console.cloud.google.com/)

## Setup Instructions

### 1. Create a Google Cloud Project

1. Go to the [Google Cloud Console](https://console.cloud.google.com/)
2. Click on the project dropdown at the top of the page and select "New Project"
3. Enter a name for your project and click "Create"
4. Select your newly created project from the project dropdown

### 2. Enable the YouTube Data API v3

1. In your project, go to "APIs & Services" > "Library"
2. Search for "YouTube Data API v3"
3. Click on the API in the results
4. Click "Enable"

### 3. Create OAuth 2.0 Credentials

1. Go to "APIs & Services" > "Credentials"
2. Click "Create Credentials" and select "OAuth client ID"
3. If prompted, configure the OAuth consent screen:
   - User Type: External
   - App name: "Soccer Camera YouTube Uploader" (or your preferred name)
   - User support email: Your email address
   - Developer contact information: Your email address
   - Add the following scopes:
     - `https://www.googleapis.com/auth/youtube.upload`
     - `https://www.googleapis.com/auth/youtube` (required for playlist operations)
   - Add your email as a test user
   - Under **Audience**, click **Publish app** to move it from *Testing* to *In production*.
     While it is in Testing, Google ends the sign-in after 7 days and uploads stop until you
     authorize again. Google may first ask for a home page, a privacy policy link and an
     authorized domain under **Branding**. When you authorize, Google says it hasn't verified the
     app; that is expected for your own project: choose **Advanced**, then **Go to** your app,
     then **Allow**.
4. Create the OAuth client ID:
   - Application type: Desktop app
   - Name: "Soccer Camera YouTube Uploader" (or your preferred name)
5. Click "Create"
6. **Important**: After creating the client ID, click on it to edit and add the following Authorized redirect URIs:
   - `http://localhost:8080/` (note the trailing slash)
7. Click "Save"
8. Download the JSON file by clicking the download icon
9. Rename the downloaded file to `client_secret.json`

### 4. Configure the Application

1. Place the `client_secret.json` file in the `youtube` directory inside your storage path
   - The application will automatically create this directory if it doesn't exist
   - For example, if your storage path is `/path/to/storage`, place the file at `/path/to/storage/youtube/client_secret.json`
2. Update the `config.ini` file to enable YouTube uploads:
   ```ini
   [YOUTUBE]
   enabled = true
   privacy_status = unlisted
   
   # Playlist configuration for processed videos
   [youtube.playlist.processed]
   # Format string for playlist name. Available variables: {my_team_name}, {opponent_team_name}, {location}
   name_format = {my_team_name} 2013s
   description = Processed videos for {my_team_name} 2013s team
   privacy_status = unlisted
   
   # Playlist configuration for raw videos
   [youtube.playlist.raw]
   # Format string for playlist name. Available variables: {my_team_name}, {opponent_team_name}, {location}
   name_format = {my_team_name} 2013s - Full Field
   description = Raw full field videos for {my_team_name} 2013s team
   privacy_status = unlisted
   ```

### 5. First-time Authentication

When the application attempts to upload a video for the first time, it will:

1. Open a browser window asking you to sign in to your Google account
2. Request permission to upload videos to YouTube on your behalf
3. After granting permission, you'll be redirected to a "localhost" page
4. The application will automatically receive the authorization code and save the token

This authentication process only needs to be completed once. Subsequent uploads will use the saved token.

## Video Title and Playlist Features

### Video Title Format

Videos are automatically titled using the following format:
- Tracked video (follows the ball): `<my_team_name> vs <opponent_team_name> – YYYY-MM-DD`
- Full-field video: the same with ` – Full Field` at the end

For example:
- Tracked video: "U12 Girls Blue vs Lakeside Rovers – 2026-12-23"
- Full-field video: "U12 Girls Blue vs Lakeside Rovers – 2026-12-23 – Full Field"

The date is the game's date in `match_info.ini` when it has one, otherwise the date in the
recording folder's name. With neither, the title has no date. YouTube allows 100 characters,
so very long team names are shortened. Playlist names do not include the date.

### Playlist Features

Videos are automatically added to playlists based on the configuration:

1. **Processed Videos**: Added to a playlist named according to the format in `youtube.playlist.processed.name_format`
   - Default: `{my_team_name} 2013s`

2. **Raw Videos**: Added to a playlist named according to the format in `youtube.playlist.raw.name_format`
   - Default: `{my_team_name} 2013s - Full Field`

If a playlist with the specified name doesn't exist, it will be created automatically.

You can customize the playlist naming format in the configuration UI under Settings > YouTube Upload Settings > Playlist Configuration.

## Troubleshooting

- **Error: "redirect_uri_mismatch"**: This means the redirect URI used by the application doesn't match any authorized URIs in your Google Cloud Console. Make sure you've added both versions (with and without trailing slash) of the redirect URIs to your OAuth client:
  - `http://localhost:8080/` (with trailing slash)
  - `http://localhost:8080` (without trailing slash)
  - `http://127.0.0.1:8080/` (with trailing slash)
  - `http://127.0.0.1:8080` (without trailing slash)

- **Error: "insufficientPermissions"**: Make sure you've added all required scopes to your OAuth consent screen:
  - `https://www.googleapis.com/auth/youtube.upload`
  - `https://www.googleapis.com/auth/youtube`
  
  You may need to delete your existing `token.json` file and re-authenticate if you've updated the scopes.

- **Error: "invalid_grant"**: The token may have expired. Delete the `token.json` file and restart the authentication process.
- **Error: "quota exceeded"**: YouTube API has daily quotas. If you exceed them, you'll need to wait until the quota resets.
- **Error: "unauthorized_client"**: Ensure your OAuth consent screen is properly configured and your application has the correct scopes.

For more information, refer to the [YouTube Data API documentation](https://developers.google.com/youtube/v3/docs). 