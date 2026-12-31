import os
from functools import lru_cache
from botocore.config import Config
from langchain_aws import ChatBedrockConverse

@lru_cache(maxsize = None)
def chat_model(setting):
    """ The Bedrock model named in an app setting, eg AGENT_MODEL.
    Built on first use, so tests need no keys.
    boto3 reads the AWS keys from the app settings"""
    return ChatBedrockConverse(
        model = os.environ[setting],
        region_name=os.environ["AWS_REGION"],
        temperature=1,
        config=Config(read_timeout = 180, retries={"max_attempts":3,
                                                   "mode":"standard"}),
    )