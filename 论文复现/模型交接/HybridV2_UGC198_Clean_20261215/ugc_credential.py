import os
import getpass

def get_token():
    value=os.environ.get("UGC_BAIDU_TOKEN","").strip() or getpass.getpass("Baidu access token: ").strip()
    if not value:
        raise ValueError("Missing token")
    return value
