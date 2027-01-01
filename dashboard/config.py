import os
from pathlib import Path
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

ENV_FILE = Path(__file__).parent / ".env"          # dashboard/.env; use .parent.parent if it sits in ev-forecast/
load_dotenv(ENV_FILE, encoding="utf-8-sig")        # utf-8-sig drops the byte-order mark Windows editors add
# The site's colours (see styles.css)
TEAL, GREEN, NAVY, INK = "#00AACC", "#8DC63F", "#1E3767", "#495057"
GREY, LIGHT, GRID = "#8A8FA3", "#B8BCC8", "#E3E6EC"
BAND = "rgba(0, 170, 204, 0.14)"                              # TEAL at 14%
FONT = "Montserrat, Helvetica Neue, Arial, sans-serif"


# The user-assigned managed identity in Azure (AZURE_CLIENT_ID picks it); your az login locally
credential = DefaultAzureCredential(managed_identity_client_id=os.environ.get("AZURE_CLIENT_ID"))
service = BlobServiceClient(os.environ["BLOB_ACCOUNT_URL"], credential=credential)
container = service.get_container_client(os.environ["BLOB_CONTAINER"])
prefix = os.environ.get("BLOB_PREFIX", "").strip("/")       # the same folder the pipeline writes to