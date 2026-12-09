
import os
from pathlib import Path

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ==========================================
# CONFIGURATION
# ==========================================

FILE_PATH = Path("output/ERC_TSA_latest.tif")
FILE_NAME = "ERC_TSA_latest.tif"

FOLDER_ID = os.environ["GOOGLE_DRIVE_FOLDER_ID"]

SCOPES = [
    "https://www.googleapis.com/auth/drive"
]


# ==========================================
# GOOGLE DRIVE AUTHENTICATION
# ==========================================

def authenticate():

    credentials = Credentials(
        token=None,
        refresh_token=os.environ["GOOGLE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["GOOGLE_CLIENT_ID"],
        client_secret=os.environ["GOOGLE_CLIENT_SECRET"],
        scopes=SCOPES
    )

    credentials.refresh(Request())

    return build(
        "drive",
        "v3",
        credentials=credentials,
        cache_discovery=False
    )


# ==========================================
# UPLOAD OR UPDATE EXISTING FILE
# ==========================================

def upload_file():

    if not FILE_PATH.is_file():
        raise FileNotFoundError(
            f"GeoTIFF not found: {FILE_PATH}"
        )

    if FILE_PATH.stat().st_size == 0:
        raise RuntimeError("GeoTIFF is empty.")

    service = authenticate()

    # Search for an existing file with the same
    # name inside the destination folder.

    query = (
        f"'{FOLDER_ID}' in parents and "
        f"name = '{FILE_NAME}' and "
        "trashed = false"
    )

    response = service.files().list(
        q=query,
        fields="nextPageToken, files(id, name)",
        page_size=100
    ).execute(num_retries=3)

    existing_files = response.get("files", [])

    if len(existing_files) > 1 or response.get("nextPageToken"):
        raise RuntimeError(
            "Multiple matching files found in Google Drive."
        )

    media = MediaFileUpload(
        str(FILE_PATH),
        mimetype="image/tiff",
        resumable=True
    )

    if existing_files:

        # Update existing file and preserve its ID.
        file_id = existing_files[0]["id"]

        result = service.files().update(
            fileId=file_id,
            media_body=media,
            fields="id,name,size,modifiedTime,webViewLink"
        ).execute(num_retries=3)

        print("Existing ERC GeoTIFF updated.")

    else:

        # Create file if this is the first run.
        metadata = {
            "name": FILE_NAME,
            "parents": [FOLDER_ID],
            "mimeType": "image/tiff"
        }

        result = service.files().create(
            body=metadata,
            media_body=media,
            fields="id,name,size,modifiedTime,webViewLink"
        ).execute(num_retries=3)

        print("New ERC GeoTIFF uploaded.")

    print(f"File name: {result['name']}")
    print(f"File ID: {result['id']}")
    print(f"Size: {result.get('size')} bytes")
    print(f"Modified: {result.get('modifiedTime')}")
    print(f"Link: {result.get('webViewLink')}")


if __name__ == "__main__":
    upload_file()
