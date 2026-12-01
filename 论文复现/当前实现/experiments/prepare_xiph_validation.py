"""Fetch evenly spaced four-frame GOPs from public Xiph CIF test sequences."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import subprocess

from experiment_paths import PROJECT


BASE_URL = "https://media.xiph.org/video/derf/y4m/"
# Each CIF source has a fixed 352x288 4:2:0 payload and a six-byte FRAME marker.
RECORD_BYTES = 352 * 288 * 3 // 2 + len(b"FRAME\n")
SOURCES = {
    "akiyo_cif": (300, 45621044),
    "football_cif": (260, 39538238),
    "mobile_cif": (300, 45621054),
    "coastguard_cif": (300, 45621044),
}


def fetch_gop(name, start, frame_count, file_size):
    header_size = file_size - frame_count * RECORD_BYTES
    first = header_size + start * RECORD_BYTES if start else 0
    last = header_size + (start + 4) * RECORD_BYTES - 1
    size = last - first + 1
    raw = subprocess.check_output([
        "curl.exe", "--fail", "--silent", "--show-error", "--connect-timeout", "12",
        "--max-time", "100", "--retry", "1", "--max-filesize", str(size), "--range", f"{first}-{last}",
        "--write-out", "\n%{http_code} %header{content-range}", f"{BASE_URL}{name}.y4m",
    ])
    payload, _, status = raw.rpartition(b"\n")
    if status != f"206 bytes {first}-{last}/{file_size}".encode("ascii") or len(payload) != size:
        raise ValueError(f"Unexpected HTTP range for {name}, starting frame {start}")
    frames = payload if start else payload[header_size:]
    if any(not frames[i * RECORD_BYTES:].startswith(b"FRAME\n") for i in range(4)):
        raise ValueError(f"Unexpected Y4M frame marker in {name}, starting frame {start}")
    if not start:
        header = payload[:header_size]
        if not header.startswith(b"YUV4MPEG2 ") or not header.endswith(b"\n"):
            raise ValueError(f"Unexpected Y4M header in {name}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gops-per-video", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 2 <= args.gops_per_video <= 65 or args.workers < 1:
        parser.error("Use 2 to 65 GOPs per video and at least one worker")
    folder = PROJECT / "data" / "generalization_xiph" / f"sample_{args.gops_per_video}gops"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = []
    print(f"Downloading {args.gops_per_video} GOPs from each of {len(SOURCES)} source videos to {folder}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        plans = {}
        jobs = {}
        for name, (frames, size) in SOURCES.items():
            starts = [4 * (i * (frames // 4 - 1) // (args.gops_per_video - 1)) for i in range(args.gops_per_video)]
            plans[name] = starts
            for start in starts:
                jobs[pool.submit(fetch_gop, name, start, frames, size)] = (name, start)
        payloads = {}
        for job in as_completed(jobs):
            name, start = jobs[job]
            payloads[name, start] = job.result()
            print(f"{len(payloads)}/{len(jobs)}  {name} frames {start}-{start + 3}", flush=True)
    for name, starts in plans.items():
        filename = f"{name}.y4m"
        destination = folder / filename
        sample = b"".join(payloads[name, start] for start in starts)
        partial = destination.with_suffix(".part")
        partial.write_bytes(sample)
        partial.replace(destination)
        manifest.append({"file": filename, "source_url": f"{BASE_URL}{filename}",
                         "source_frames": SOURCES[name][0], "source_gop_starts": starts,
                         "sha256": hashlib.sha256(sample).hexdigest()})
    (folder / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {folder}", flush=True)


if __name__ == "__main__":
    main()
