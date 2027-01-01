import io, os
import pandas as pd
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

#Managed Identity in Azure
credential = DefaultAzureCredential(managed_identity_client_id=os.environ.get("AZURE_CLIENT_ID"))
service = BlobServiceClient(os.environ["BLOB_ACCOUNT_URL"], credential=credential)
container = service.get_container_client(os.environ["BLOB_CONTAINER"])
prefix = os.environ.get("BLOB_PREFIX", "").strip("/")


def get_path(path):
    return f'{prefix}/{path}' if prefix else path

def read_csv(path,**kw):
    return pd.read_csv(io.BytesIO(container.download_blob(get_path(path)).readall()),**kw)

def write_csv(df, path):
    container.upload_blob(get_path(path),df.to_csv(index=False),overwrite=True)

def append_csv(df, path):
    if container.get_blob_client(get_path(path)).exists():
        df = pd.concat([read_csv(path),df], ignore_index=True)
    write_csv(df,path)
    
def write_text(text, path):
    container.upload_blob(get_path(path),text, overwrite=True)
    
def read_text(path):
    return container.download_blob(get_path(path)).readall().decode()

def exists(path):
    return container.get_blob_client(get_path(path)).exists()