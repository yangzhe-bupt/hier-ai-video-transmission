"""Run the fixed 6-bit LAN codec and attach the source audio at the receiver."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile

import cv2


ROOT = Path(__file__).resolve().parent
MAX_AUDIO = 16 * 1024 * 1024
SOCKET_TIMEOUT = 120


def ffmpeg_location(explicit):
    if explicit:
        return str(explicit.resolve(strict=True))
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise SystemExit("FFmpeg is required. Pass --ffmpeg or install imageio-ffmpeg.") from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def media_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or frames < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Unable to read video frame count or FPS: {path}")
        return frames, fps
    finally:
        cap.release()


def transcode_audio(ffmpeg, source, frames, fps, output):
    subprocess.run([
        ffmpeg, "-hide_banner", "-v", "error", "-nostdin", "-n", "-i", str(source),
        "-map", "0:a:0", "-vn", "-af", "aresample=async=1:first_pts=0,apad",
        "-t", f"{frames/fps:.9f}", "-c:a", "aac", "-b:a", "96k", str(output),
    ], check=True)


def mux_audio(ffmpeg, video, audio, output, expected_frames):
    subprocess.run([
        ffmpeg, "-hide_banner", "-v", "error", "-nostdin", "-n", "-i", str(video),
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
        "-movflags", "+faststart", str(output),
    ], check=True)
    frames, _ = media_info(output)
    if frames != expected_frames:
        raise RuntimeError(f"Muxed frame count changed: {frames} vs {expected_frames}")


def read_exact(conn, size):
    data = bytearray()
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Audio TCP connection ended before the data was complete")
        data.extend(chunk)
    return bytes(data)


def send_audio(conn, audio, run_id, frames, fps):
    payload = audio.read_bytes()
    if not 0 < len(payload) <= MAX_AUDIO:
        raise ValueError("AAC payload is empty or exceeds the configured size limit")
    metadata = json.dumps({"run_id": run_id, "bytes": len(payload), "frames": frames, "fps": fps,
                           "sha256": hashlib.sha256(payload).hexdigest()}).encode("utf-8")
    conn.sendall(struct.pack("!I", len(metadata)) + metadata)
    conn.sendall(payload)
    if read_exact(conn, 2) != b"OK":
        raise RuntimeError("Receiver did not confirm its audio mux")
    return len(payload)


def receive_audio(conn, run_id, expected_frames, expected_fps):
    length, = struct.unpack("!I", read_exact(conn, 4))
    if not 0 < length <= 4096:
        raise ValueError("Invalid audio header length")
    meta = json.loads(read_exact(conn, length))
    if (meta["run_id"] != run_id or meta["frames"] != expected_frames
            or not math.isclose(meta["fps"], expected_fps, rel_tol=0, abs_tol=.01)):
        raise ValueError("Audio run ID, frame count or FPS does not match the received video")
    size = meta["bytes"]
    if not isinstance(size, int) or not 0 < size <= MAX_AUDIO:
        raise ValueError("Invalid AAC payload length")
    payload = read_exact(conn, size)
    if hashlib.sha256(payload).hexdigest() != meta["sha256"]:
        raise ValueError("Invalid AAC payload checksum")
    return payload


def run_video(args, output):
    subprocess.run([sys.executable, "-B", "-m", "adaptive.lan6_preflight",
                    "--model", "wide", "--verify-only"], cwd=ROOT, check=True)
    cmd = [sys.executable, "-B", "-u", "-m", "adaptive.common32_udp", "--model", "wide",
           "--seconds", str(args.seconds), args.role, "--checkpoint", "assets/wide/best.pt",
           "--device", "cpu", "--port", str(args.video_port), "--output", str(output),
           "--control-timeout", "5", "--control-attempts", "12"]
    if args.role == "send":
        cmd += ["--host", args.host, "--video", str(args.video), "--policy", "fixed", "--fixed-bits", "6",
                "--pacing-bps", "20000000", "--initial-bps", "20000000", "--deadline-ms", "2000",
                "--repair-attempts", "4", "--no-lossless-compression"]
    else:
        cmd += ["--bind", args.bind, "--idle-timeout", "300"]
    subprocess.run(cmd, cwd=ROOT, check=True)
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    if result.get("status") != "completed":
        raise RuntimeError(f"Video session did not complete: {output}")
    return result


def sender(args, ffmpeg, output):
    count, fps = media_info(args.video)
    frames = round(args.seconds * fps)
    if not 0 < frames <= count:
        raise ValueError("Source is shorter than the requested segment")
    with tempfile.TemporaryDirectory(prefix=".audio_", dir=output.parent) as scratch:
        audio = Path(scratch) / "source.m4a"
        transcode_audio(ffmpeg, args.video, frames, fps, audio)
        result = run_video(args, output)
        if result["frames"] != frames:
            raise RuntimeError("Sender frame count did not match the prepared audio segment")
        with socket.create_connection((args.host, args.audio_port), timeout=SOCKET_TIMEOUT) as conn:
            sent = send_audio(conn, audio, args.run_id, frames, fps)
    return {"audio_payload_bytes": sent, "frames": frames, "fps": fps}


def receiver(args, ffmpeg, output):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((args.bind, args.audio_port))
        listener.listen(1)
        print(f"Receiver listening for audio on TCP {args.audio_port}", flush=True)
        result = run_video(args, output)
        video = output / "reconstructed.mp4"
        frames, fps = media_info(video)
        if frames != result["frames"]:
            raise RuntimeError("Received MP4 has the wrong frame count")
        listener.settimeout(SOCKET_TIMEOUT)
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(SOCKET_TIMEOUT)
            payload = receive_audio(conn, args.run_id, frames, fps)
            raw = output / "original_audio.m4a"
            raw.write_bytes(payload)
            finished = output / "reconstructed_with_audio.mp4"
            mux_audio(ffmpeg, video, raw, finished, frames)
            conn.sendall(b"OK")
    return {"audio_payload_bytes": len(payload), "frames": frames, "fps": fps, "av_file": str(finished)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("send", "receive"))
    p.add_argument("--run-id", required=True, help="Both ends must use the same unused token")
    p.add_argument("--host", help="Receiver LAN IPv4, used by the sender")
    p.add_argument("--video", type=Path, help="Original video with an audio track, used by the sender")
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--ffmpeg", type=Path)
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--video-port", type=int, default=19527)
    p.add_argument("--audio-port", type=int, default=19528)
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.run_id):
        p.error("--run-id must be 1 to 40 letters, digits, dashes or underscores")
    if not 0 < args.seconds <= 600:
        p.error("--seconds must be greater than 0 and at most 600")
    if any(not 1 <= port <= 65535 for port in (args.video_port, args.audio_port)):
        p.error("Ports must be between 1 and 65535")
    if args.role == "send":
        if not args.host or not args.video or not args.video.is_file():
            p.error("Sender requires --host and an existing --video")
        args.video = args.video.resolve()
    return args


def main():
    args = parse_args()
    if not (ROOT / "bundle_manifest.json").is_file():
        raise SystemExit("Place lan6_audio.py in the unpacked 6-bit bundle directory.")
    ffmpeg = ffmpeg_location(args.ffmpeg)
    output = ROOT / "outputs" / f"lan6_av_{args.run_id}_{args.role}"
    if output.exists():
        raise SystemExit(f"Output already exists, use a new --run-id: {output}")
    output.parent.mkdir(exist_ok=True)
    print(f"Output: {output}", flush=True)
    report = sender(args, ffmpeg, output) if args.role == "send" else receiver(args, ffmpeg, output)
    report.update(status="completed", run_id=args.run_id, role=args.role,
                  video_port_udp=args.video_port, audio_port_tcp=args.audio_port)
    (output / "audio_result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
