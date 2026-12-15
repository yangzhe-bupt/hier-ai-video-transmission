"""UGC manifest and optional Baidu streaming helpers. No account configuration included."""
import hashlib, json, os
from pathlib import Path,PurePosixPath
from urllib.parse import parse_qs,quote,urlencode,urlsplit
from urllib.request import HTTPRedirectHandler,Request,build_opener
MANIFEST=Path(__file__).resolve().parent/"data/manifest.json"
CACHE=Path(os.environ.get("UGC_CACHE","D:/Datasets/YouTube_UGC_robustness")).resolve()
GIB=1024**3
REMOTE=os.environ.get("UGC_REMOTE","/Datasets/YouTube_UGC_720p")
def check_url(url):
    fields = urlsplit(url)
    host = fields.hostname or ""
    if (fields.scheme != "https" or fields.username or fields.password
            or not any(host == domain or host.endswith("." + domain)
                       for domain in ("baidu.com", "baidupcs.com"))):
        raise ValueError("Baidu returned a link outside the allowed HTTPS domains")

class BaiduRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        check_url(new_url)
        return super().redirect_request(request, response, code, message, headers, new_url)

class Baidu:
    def __init__(self, token):
        self.token = token
        self.opener = build_opener(BaiduRedirect())

    def api(self, endpoint, **params):
        params["access_token"] = self.token
        request = f"https://pan.baidu.com/rest/2.0/xpan/{endpoint}?" + urlencode(params)
        with self.opener.open(request, timeout=45) as response:
            data = json.load(response)
        if data.get("errno", 0):
            raise RuntimeError(f"Baidu {params['method']} rejected the request (errno {data['errno']}).")
        return data

    def files(self, remote, wanted):
        found = {}
        pending = [remote]
        while pending:
            directory = pending.pop()
            for start in range(0, 2000, 100):
                page = self.api("file", method="list", dir=directory, start=start, limit=100)["list"]
                for row in page:
                    path = PurePosixPath(row["path"])
                    if path.parent != PurePosixPath(directory) or path.name in {".", ".."}:
                        raise RuntimeError("Unexpected path returned from Baidu file listing")
                    if row["isdir"]:
                        pending.append(str(path))
                    elif path.name in wanted:
                        if path.name in found:
                            raise RuntimeError(f"Duplicate file in the Baidu folder: {path.name}")
                        found[path.name] = row
                if len(page) < 100:
                    break
            else:
                raise RuntimeError("Cloud folder too large for the dataset lookup; specify its dataset subfolder.")
        return found

    def stream(self, fs_id, offset):
        items = self.api("multimedia", method="filemetas", fsids=json.dumps([fs_id]), dlink=1)["list"]
        if len(items) != 1 or not items[0].get("dlink"):
            raise RuntimeError("The Baidu token cannot obtain a direct download link")
        url = items[0]["dlink"]
        check_url(url)
        if "access_token" not in parse_qs(urlsplit(url).query):
            url += ("&" if urlsplit(url).query else "?") + "access_token=" + quote(self.token, safe="")
        headers = {"User-Agent": "pan.baidu.com", "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        return self.opener.open(Request(url, headers=headers), timeout=60)

def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").digest()

def fetch_clip(client, file_id, target, expected_size, expected_md5):
    if target.exists():
        if target.stat().st_size != expected_size or file_digest(target) != expected_md5:
            raise RuntimeError(f"Local file does not match the manifest: {target.name}")
        print("  Already verified.", flush=True)
        return
    part = target.with_suffix(".mkv.part")
    offset = part.stat().st_size if part.exists() else 0
    if offset < expected_size:
        with client.stream(file_id, offset) as response:
            if offset:
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or content_range != f"bytes {offset}-{expected_size - 1}/{expected_size}":
                    raise RuntimeError(f"Baidu did not honor the resume range for {target.name}.")
            elif response.status != 200:
                raise RuntimeError(f"Unexpected Baidu download status for {target.name}.")
            with part.open("ab") as output:
                reported = offset
                while chunk := response.read(1024**2):
                    if offset + len(chunk) > expected_size:
                        raise RuntimeError(f"Baidu sent more bytes than expected for {target.name}.")
                    output.write(chunk)
                    offset += len(chunk)
                    if offset - reported >= 32 * 1024**2:
                        print(f"  {100 * offset / expected_size:.1f}%", flush=True)
                        reported = offset
    if part.stat().st_size != expected_size or file_digest(part) != expected_md5:
        raise RuntimeError(f"File verification failed for {target.name}. The partial file was kept.")
    part.rename(target)
    print("  Size and MD5 verified.", flush=True)
