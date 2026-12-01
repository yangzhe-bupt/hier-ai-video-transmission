"""Verify the packaged Step46 checkpoint and reconstruct an input video."""

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
VARIANT = "residual_branches_moe_3bit"


@torch.inference_mode()
def verify(args, model):
    capture = cv2.VideoCapture(str(args.video))
    writer = None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "reconstruction.mp4"
    shape = {}

    def save_shape(name):
        def hook(_module, _inputs, output):
            shape[name] = list(output.shape)
        return hook

    hooks = [getattr(model, f"{name}_quantizer").register_forward_hook(save_shape(name))
             for name in ("common", "individual")]
    total_sse = 0.0
    total_pixels = 0
    gops = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot open video or read its FPS: {args.video}")
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (256, 256))
        if not writer.isOpened():
            raise OSError(f"Cannot open video writer: {destination}")
        for group in range(args.max_gops):
            frames = []
            for _ in range(4):
                ok, frame = capture.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if min(h, w) < 256:
                    raise ValueError("Each frame must be at least 256×256 for center cropping")
                top, left = (h - 256) // 2, (w - 256) // 2
                frames.append(cv2.cvtColor(frame[top:top + 256, left:left + 256], cv2.COLOR_BGR2RGB))
            if len(frames) < 4:
                break
            x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[None].to(args.device).float() / 255
            y = model(x)[0]
            if x.shape != y.shape or not torch.isfinite(y).all():
                raise RuntimeError("Invalid reconstructed tensor")
            sse = (y - x).square().sum(dtype=torch.float64).item()
            total_sse += sse
            total_pixels += x.numel()
            gops.append({"start_frame": group * 4, "psnr_db": -10 * math.log10(max(sse / x.numel(), 1e-12))})
            for frame in y[0].clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy():
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        for hook in hooks:
            hook.remove()
        capture.release()
        if writer is not None:
            writer.release()
    if not gops:
        raise ValueError("Video did not contain a complete GOP")
    check = cv2.VideoCapture(str(destination))
    try:
        if not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != 4 * len(gops):
            raise RuntimeError("Reconstruction MP4 did not contain the expected frame count")
    finally:
        check.release()
    with args.checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"model_variant": VARIANT, "checkpoint_sha256": digest, "frames": 4 * len(gops), "fps": fps,
            "quantized_shapes_btchw": shape, "gops": gops, "psnr_db": -10 * math.log10(max(total_sse / total_pixels, 1e-12)),
            "metric": "RGB float32 center crop, pooled MSE before MP4 encoding", "device": args.device,
            "python": sys.version.split()[0], "torch": torch.__version__, "opencv": cv2.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "best.pt")
    parser.add_argument("--video", type=Path, default=HERE / "verification" / "original.mp4")
    parser.add_argument("--output-dir", type=Path, default=HERE / "verification_local")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-gops", type=int, default=4)
    args = parser.parse_args()
    if args.max_gops < 1 or args.device == "cuda" and not torch.cuda.is_available():
        parser.error("A positive GOP count and the selected device are required")
    sys.path[:0] = [str(HERE / "source" / folder) for folder in ("tools", "step")]
    factory = importlib.import_module("40_residual_full_codec").factory
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["config"]["model_variant"] != VARIANT:
        parser.error(f"Expected the {VARIANT} checkpoint")
    model = factory(VARIANT)
    model.load_state_dict(state["model"], strict=True)
    metrics = verify(args, model.to(args.device).eval())
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{VARIANT}: {metrics['frames']} frames | RGB PSNR {metrics['psnr_db']:.6f} dB")
    print(args.output_dir / "reconstruction.mp4")


if __name__ == "__main__":
    main()
