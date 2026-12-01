"""Resume, verify and store the full REDS Sharp archives and Xiph clips on D:."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import hashlib
import json
import msvcrt
from pathlib import Path
import shutil
import subprocess
from time import monotonic, sleep
import zipfile

from prepare_xiph_validation import BASE_URL, RECORD_BYTES, SOURCES


ROOT = Path(r"D:\Datasets")
REDS_URL = "https://hf-mirror.com/datasets/snah/REDS/resolve/main/"


@dataclass(frozen=True)
class DatasetFile:
    path: Path
    url: str
    size: int
    chunk_size: int
    sha256: str = ""
    frames: int = 0


GROUPS = {
    "train": [DatasetFile(ROOT / "REDS/train_sharp.zip", REDS_URL + "train_sharp.zip?download=true",
                          34261573976, 16 << 20, "620294c1c3f23ed26c5ea228633770469c0b28e57d31eb41dc77deb401c6681b")],
    "validation": [DatasetFile(ROOT / "REDS/val_sharp.zip", REDS_URL + "val_sharp.zip?download=true",
                               4273865704, 8 << 20, "53f6ce4791ed3cfca747ff8982ba29b6e8b7cc1927eed742458f45ed93a1a279")],
    "xiph": [DatasetFile(ROOT / f"Xiph/derf_cif/{name}.y4m", f"{BASE_URL}{name}.y4m", size, 2 << 20, frames=frames)
             for name, (frames, size) in SOURCES.items()],
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fetch_chunk(asset, pending_dir, number):
    start = number * asset.chunk_size
    length = min(asset.size - start, asset.chunk_size)
    end = start + length - 1
    temporary = pending_dir / f"{number}.partial"
    ready = temporary.with_suffix(".ready")
    if ready.is_file() and ready.stat().st_size == length:
        return number, start, length, ready
    url = f"{asset.url}&offset={start}" if asset.sha256 else asset.url
    for attempt in range(1, 7):
        response = subprocess.run([
            "curl.exe", "--fail", "--silent", "--show-error", "--location", "--connect-timeout", "15",
            "--max-time", "480", "--speed-time", "45", "--speed-limit", "2048", "--max-filesize", str(length),
            "--range", f"{start}-{end}", "--output", str(temporary), "--write-out", "%{http_code} %header{content-range}",
            url,
        ], capture_output=True, text=True, encoding="utf-8", errors="replace")
        expected = f"206 bytes {start}-{end}/{asset.size}"
        if (response.returncode == 0 and response.stdout.strip() == expected
                and temporary.is_file() and temporary.stat().st_size == length):
            temporary.replace(ready)
            return number, start, length, ready
        print(f"{asset.path.name}: retry {attempt}/6 for chunk {number} (curl={response.returncode}, "
              f"HTTP range={response.stdout.strip()!r})", flush=True)
        sleep(5 * attempt)
    raise RuntimeError(f"Could not download bytes {start}-{end} of {asset.path.name}. Restart to resume verified chunks.")


def verify(asset, path):
    if path.stat().st_size != asset.size:
        raise ValueError(f"Size mismatch in {path}")
    with path.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if asset.sha256:
        if actual_hash != asset.sha256:
            raise ValueError(f"Publisher SHA-256 mismatch for {path}")
        with zipfile.ZipFile(path) as archive:
            count = sum(member.filename.endswith(".png") for member in archive.infolist())
        expected = 24000 if asset.path.name.startswith("train") else 3000
        if count != expected:
            raise ValueError(f"Expected {expected} PNG frames in {path}, got {count}")
    else:
        with path.open("rb") as stream:
            header = stream.read(asset.size - asset.frames * RECORD_BYTES)
            if not header.startswith(b"YUV4MPEG2 ") or not header.endswith(b"\n"):
                raise ValueError(f"Invalid source header in {path}")
            for frame in range(asset.frames):
                if stream.read(len(b"FRAME\n")) != b"FRAME\n":
                    raise ValueError(f"Invalid frame {frame} in {path}")
                stream.seek(RECORD_BYTES - len(b"FRAME\n"), 1)
    return actual_hash


def print_progress(asset, directory, completed, started, initial_bytes):
    active = 0
    for part in directory.glob("*.partial"):
        number = int(part.stem)
        if number not in completed:
            try:
                active += min(part.stat().st_size, asset.chunk_size)
            except FileNotFoundError:
                pass
    committed = sum(min(asset.size - index * asset.chunk_size, asset.chunk_size) for index in completed)
    speed = max(0, (committed + active - initial_bytes) / max(1, monotonic() - started))
    print(f"{asset.path.name}: {100 * committed / asset.size:5.1f}% verified ranges, "
          f"{(committed + active) / 1e9:.3f}/{asset.size / 1e9:.3f} GB transferred, {speed / 1e6:.2f} MB/s", flush=True)


def download(asset, workers):
    asset.path.parent.mkdir(parents=True, exist_ok=True)
    directory = asset.path.parent / f".{asset.path.name}.download"
    directory.mkdir(exist_ok=True)
    part = directory / "archive.part"
    state_path = directory / "progress.json"
    signature = {"size": asset.size, "chunk_size": asset.chunk_size, "url": asset.url}
    count = (asset.size + asset.chunk_size - 1) // asset.chunk_size
    with (directory / "run.lock").open("a+b") as lease:
        lease.seek(0)
        msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
        if asset.path.is_file():
            actual_hash = verify(asset, asset.path)
        else:
            completed = set()
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                completed = set(state["completed"])
                if (state["source"] != signature or not part.is_file() or part.stat().st_size != asset.size
                        or not completed <= set(range(count))):
                    raise ValueError(f"The recorded download state is inconsistent for {asset.path}")
            else:
                if shutil.disk_usage(directory).free < asset.size + workers * asset.chunk_size:
                    raise OSError(f"Insufficient space for {asset.path}")
                with part.open("wb") as stream:
                    stream.truncate(asset.size)
            started = last_message = monotonic()
            initial_bytes = sum(min(asset.size - index * asset.chunk_size, asset.chunk_size) for index in completed)
            print(f"Starting {asset.path} with {len(completed)}/{count} ranges already saved", flush=True)
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                pending = {pool.submit(fetch_chunk, asset, directory, index) for index in range(count)
                           if index not in completed}
                with part.open("r+b") as stream:
                    while pending:
                        finished, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                        for job in finished:
                            number, start, length, data = job.result()
                            stream.seek(start)
                            with data.open("rb") as source:
                                shutil.copyfileobj(source, stream, 1024 * 1024)
                            if stream.tell() != start + length:
                                raise OSError(f"Range write incomplete for {asset.path}")
                            stream.flush()
                            completed.add(number)
                            write_json(state_path, {"source": signature, "completed": sorted(completed)})
                            data.unlink()
                        if monotonic() - last_message >= 10 or not pending:
                            print_progress(asset, directory, completed, started, initial_bytes)
                            last_message = monotonic()
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            print(f"Checking integrity of {asset.path.name}", flush=True)
            actual_hash = verify(asset, part)
            part.replace(asset.path)
        write_json(asset.path.with_suffix(asset.path.suffix + ".verified.json"),
                   {"source": asset.url, "bytes": asset.size, "sha256": actual_hash,
                    "matched_publisher_sha256": bool(asset.sha256), "frames": asset.frames or None})
        print(f"Verified {asset.path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=tuple(GROUPS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error("Use 1 to 24 download workers")
    for asset in GROUPS[args.group]:
        download(asset, args.workers)


if __name__ == "__main__":
    main()
