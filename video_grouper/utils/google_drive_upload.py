"""Google Drive file uploader using YouTube OAuth client credentials.

Reuses the install's YouTube OAuth client (``{storage}/youtube/client_secret.json``).
That client MUST be a Google Cloud **"Desktop app"** OAuth client: the interactive
consent flow uses a loopback redirect (``http://localhost:<port>``), which Google
only allows for Desktop clients. A "Web" client (its redirects are fixed, e.g. a
Supabase callback) fails the browser flow with ``redirect_uri_mismatch``. See
``authenticate`` for the pre-flight check that surfaces this clearly.
"""

import json
import logging
import mimetypes
import os
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from video_grouper.utils.private_files import write_private

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.file"]


class GoogleDriveUploader:
    """Uploads files to Google Drive, reusing the YouTube OAuth client credentials."""

    def __init__(self, storage_path: str) -> None:
        self.storage_path = storage_path
        self.client_secret_path = os.path.join(
            storage_path, "youtube", "client_secret.json"
        )
        self.token_dir = os.path.join(storage_path, "google_drive")
        self.token_path = os.path.join(self.token_dir, "token.json")
        self.credentials: Credentials | None = None
        self.service = None

    def authenticate(self, interactive: bool = False) -> None:
        """Authenticate with Google Drive API.

        Args:
            interactive: If True, open a browser for OAuth consent when needed.
                If False, raise an error when no valid token is available.

        Raises:
            RuntimeError: If no valid token exists and interactive mode is disabled,
                or if the OAuth client is a "Web" (not "Desktop app") client.
            FileNotFoundError: If the client_secret.json file is missing.
        """
        if not os.path.exists(self.client_secret_path):
            raise FileNotFoundError(
                f"OAuth client secret not found at {self.client_secret_path}. "
                "Ensure YouTube OAuth credentials are set up first."
            )

        creds: Credentials | None = None

        if os.path.exists(self.token_path):
            logger.info("Loading existing Google Drive token from %s", self.token_path)
            creds = Credentials.from_authorized_user_file(self.token_path, SCOPES)

        if creds and creds.valid:
            logger.info("Existing Google Drive token is valid.")
            self.credentials = creds
            self.service = build("drive", "v3", credentials=self.credentials)
            return

        if creds and creds.expired and creds.refresh_token:
            logger.info("Refreshing expired Google Drive token.")
            try:
                creds.refresh(Request())
                self._save_token(creds)
                self.credentials = creds
                self.service = build("drive", "v3", credentials=self.credentials)
                return
            except Exception:
                logger.warning("Token refresh failed. Re-authentication required.")
                creds = None

        if not interactive:
            raise RuntimeError(
                "No valid Google Drive token available and interactive mode is disabled. "
                "Run with interactive=True to authenticate via browser."
            )

        # The browser consent flow (run_local_server) uses a loopback redirect,
        # which Google only allows for "Desktop app" OAuth clients. A "Web" client
        # would fail deep inside the flow with a cryptic redirect_uri_mismatch —
        # surface it here with an actionable message instead.
        try:
            with open(self.client_secret_path, encoding="utf-8") as fh:
                client_type = next(iter(json.load(fh)), None)
        except (OSError, ValueError, StopIteration):
            client_type = None
        if client_type == "web":
            raise RuntimeError(
                f"The OAuth client at {self.client_secret_path} is a 'Web' client, "
                "but interactive Google Drive auth requires a 'Desktop app' client "
                "(the browser flow's loopback redirect is only allowed for Desktop "
                "clients). Create an OAuth client of type 'Desktop app' in your "
                "Google Cloud project and use its client_secret.json."
            )

        logger.info("Starting interactive OAuth flow for Google Drive.")
        flow = InstalledAppFlow.from_client_secrets_file(
            self.client_secret_path, SCOPES
        )
        creds = flow.run_local_server(port=0)
        self._save_token(creds)
        self.credentials = creds
        self.service = build("drive", "v3", credentials=self.credentials)
        logger.info("Google Drive authentication successful.")

    def _save_token(self, creds: Credentials) -> None:
        """Save OAuth token to disk."""
        Path(self.token_dir).mkdir(parents=True, exist_ok=True)
        write_private(self.token_path, creds.to_json())
        logger.info("Google Drive token saved to %s", self.token_path)

    def upload_file(
        self, file_path: str, folder_id: str, filename: str | None = None
    ) -> str:
        """Upload a file to a Google Drive folder.

        Args:
            file_path: Path to the local file to upload.
            folder_id: Google Drive folder ID to upload into.
            filename: Optional name for the file in Drive. Defaults to the local filename.

        Returns:
            The Google Drive file ID of the uploaded file.

        Raises:
            RuntimeError: If not authenticated.
            FileNotFoundError: If the local file does not exist.
        """
        if self.service is None:
            raise RuntimeError("Not authenticated. Call authenticate() first.")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        if filename is None:
            filename = os.path.basename(file_path)

        mime_type, _ = mimetypes.guess_type(file_path)
        if mime_type is None:
            mime_type = "application/octet-stream"

        file_metadata: dict = {
            "name": filename,
            "parents": [folder_id],
        }

        media = MediaFileUpload(file_path, mimetype=mime_type, resumable=True)

        logger.info(
            "Uploading '%s' to Google Drive folder %s (MIME: %s)",
            filename,
            folder_id,
            mime_type,
        )

        file = (
            self.service.files()
            .create(body=file_metadata, media_body=media, fields="id")
            .execute()
        )

        file_id: str = file.get("id")
        logger.info("Upload complete. File ID: %s", file_id)
        return file_id

    def create_shareable_link(self, file_id: str) -> str:
        """Set a file to 'anyone with the link can view' and return the share URL.

        Args:
            file_id: Google Drive file ID.

        Returns:
            The shareable URL for the file.

        Raises:
            RuntimeError: If not authenticated.
        """
        if self.service is None:
            raise RuntimeError("Not authenticated. Call authenticate() first.")

        permission: dict = {
            "type": "anyone",
            "role": "reader",
        }

        self.service.permissions().create(
            fileId=file_id,
            body=permission,
            fields="id",
        ).execute()

        share_url = f"https://drive.google.com/file/d/{file_id}/view?usp=sharing"
        logger.info("Shareable link created: %s", share_url)
        return share_url

    def upload_and_share(
        self, file_path: str, folder_id: str, filename: str | None = None
    ) -> str:
        """Upload a file and create a shareable link.

        Args:
            file_path: Path to the local file to upload.
            folder_id: Google Drive folder ID to upload into.
            filename: Optional name for the file in Drive. Defaults to the local filename.

        Returns:
            The shareable URL for the uploaded file.
        """
        file_id = self.upload_file(file_path, folder_id, filename)
        return self.create_shareable_link(file_id)
