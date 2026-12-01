"""Export a complete 6-bit Common32 reconstruction and selected frame comparisons."""

import argparse
from datetime import datetime
import importlib
import math
from pathlib import Path
import sys

import cv2
from PIL import Image, ImageDraw, ImageFont
import torch

from evaluate_6bit_packet_erasure import decode_video, encode_levels, load_codec
from evaluate_spatial32_clean import masked_sse, refine_latent
from experiment_paths import HERE, OUTPUTS, PROJECT, output_directory
from spatial32_6bit_stream import BITS


def read_gops(capture):
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
        if len(frames) == 4:
            yield frames
            frames = []
    if frames:
        yield frames


def rgb_frames(video, geometry):
    height, width = geometry["resized_hw"]
    top, _, left, _ = geometry["padding_tblr"]
    return (video[0, :, :, top:top + height, left:left + width].clamp(0, 1).mul(255).round()
            .byte().permute(0, 2, 3, 1).contiguous().cpu().numpy())


def render_preview(path, previews):
    width = 384
    height = round(previews[0][2][0].shape[0] * width / previews[0][2][0].shape[1])
    gap, margin, heading = 12, 18, 53
    image = Image.new("RGB", (2 * margin + 3 * width + 2 * gap,
                             2 * margin + len(previews) * (height + heading + gap) - gap), "#101820")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    detail = ImageFont.load_default(size=15)
    for row, (start, scores, images) in enumerate(previews):
        y = margin + row * (height + heading + gap)
        titles = (f"Reference | frame {start}", f"Direct 6-bit | {scores[0]:.2f} dB",
                  f"Optimized 6-bit | {scores[1]:.2f} dB")
        for column, (title, pixels) in enumerate(zip(titles, images, strict=True)):
            x = margin + column * (width + gap)
            draw.text((x, y), title, font=font, fill="#FFFFFF")
            if column == 0:
                draw.text((x, y + 25), "Same resized RGB input used for scoring", font=detail, fill="#C4D2DC")
            else:
                draw.text((x, y + 25), "Frame PSNR | 96 KiB per GOP", font=detail, fill="#C4D2DC")
            image.paste(Image.fromarray(pixels).resize((width, height), Image.Resampling.NEAREST), (x, y + heading))
    image.save(path)


@torch.no_grad()
def export(args, runner, model, preprocess, directory):
    source = args.video.resolve(strict=True)
    capture = cv2.VideoCapture(str(source))
    writer = None
    previews = []
    processed = 0
    video_path = directory / "reconstruction.mp4"
    preview_path = directory / "comparison.png"
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The input must report a valid frame rate")

        def decode(levels):
            return decode_video(model, levels, runner.COMMON32_VARIANT)

        for frames in read_gops(capture):
            count = len(frames)
            x, mask, geometry = preprocess(frames + [frames[-1]] * (4 - count))
            x = x.to(args.device)
            levels, _ = encode_levels(model, x, runner.COMMON32_VARIANT)
            direct = decode(levels)
            pixels = rgb_frames(direct, geometry)
            if writer is None:
                height, width = geometry["original_hw"]
                # Some MP4 encoders require even dimensions.
                size = (width + width % 2, height + height % 2)
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise OSError(f"Cannot open MP4 writer for {video_path}")
            for frame in pixels[:count]:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                restored_size = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
                writer.write(cv2.copyMakeBorder(restored_size, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE))
            if processed in args.preview_starts:
                valid = mask.to(args.device).expand_as(x)
                _, best = refine_latent(model, levels, x, valid, int(valid.sum().item()), BITS,
                                         {args.preview_steps: "final"}, .05, keep_levels=True,
                                         quantizer=model.common_quantizer, decode=decode)
                optimized = decode(best)
                index = min(1, count - 1)
                location = slice(index, index + 1)
                valid_frame = valid[:, location]
                scores = [runner.psnr(masked_sse(signal[:, location], x[:, location], valid_frame).item()
                                      / int(valid_frame.sum().item())) for signal in (direct, optimized)]
                previews.append((processed + index, scores,
                                 (rgb_frames(x, geometry)[index], pixels[index], rgb_frames(optimized, geometry)[index])))
            processed += count
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if processed == 0 or frame_count > 0 and processed != frame_count:
        raise RuntimeError(f"Decoded {processed} frames, source reports {frame_count}")
    check = cv2.VideoCapture(str(video_path))
    try:
        if not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != processed:
            raise RuntimeError("MP4 frame count did not match the input")
        if not math.isclose(check.get(cv2.CAP_PROP_FPS), fps, abs_tol=.01):
            raise RuntimeError("MP4 frame rate did not match the input")
    finally:
        check.release()
    if args.preview_starts:
        if len(previews) != len(set(args.preview_starts)):
            raise ValueError("Some preview GOPs are outside the source video")
        render_preview(preview_path, previews)
        print(f"PNG {preview_path}", flush=True)
    print(f"MP4 {video_path} | {processed} frames | {fps:.3f} fps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--preview-starts", type=int, nargs="+", default=[])
    parser.add_argument("--preview-steps", type=int, default=96)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_reconstructions")
    args = parser.parse_args()
    if args.preview_steps <= 0 or any(start < 0 or start % 4 for start in args.preview_starts):
        parser.error("Preview steps must be positive and starts must be nonnegative GOP boundaries")

    sys.path[:0] = [str(HERE.parent), str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    preprocess = importlib.import_module("57_full_frame_preprocessing").frames_to_full_gop
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = load_codec(runner, codec, args.checkpoint, runner.COMMON32_VARIANT, args.device)
    directory = output_directory(args.output_root) / f"{args.video.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    directory.mkdir(parents=True, exist_ok=False)
    export(args, runner, model, preprocess, directory)


if __name__ == "__main__":
    main()
