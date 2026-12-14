# -*- coding: utf-8 -*-
"""生成人眼对照视频（24fps）与关键帧 PNG。

输入：frames/v0/{gt,recon}.npy、frames/v3/recon.npy、detail_{v0,v3}.jsonl、loss_trace.json
输出（videos/）：
  01_原画_GT.mp4 / 02_三轮前旧版_V0.mp4 / 03_最新优化版_V3.mp4   (512x512)
  04_三联同屏对比_左原画_中旧版_右新版.mp4  (1536x600，下 88px 字幕栏)
  blind_A.mp4 / blind_B.mp4 (随机分配，仅帧号水印) + blind_answer_key.txt
关键帧 PNG：keyframes/ 晴天1、风暴救回1、雨后1（左GT中V0右V3）
编码：libx264 -crf 12 -pix_fmt yuv420p（Windows 双击可播，无明显二次压糊）
"""
from __future__ import annotations
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import ab_common as A

VID = EXP / "videos"
KEY = EXP / "keyframes"
VID.mkdir(parents=True, exist_ok=True)
KEY.mkdir(parents=True, exist_ok=True)
FFMPEG = "ffmpeg"
FONT = "C\\:/Windows/Fonts/msyh.ttc"   # ffmpeg drawtext 路径转义

SEG_LABEL = {"sunny": "晴天", "storm": "风暴丢包15%", "recovery": "雨后恢复"}


def load_detail(arm):
    return [json.loads(x) for x in (EXP / f"detail_{arm}.jsonl").read_text(encoding="utf-8").splitlines()]


def encode_rgb(frames_u8, out_path, w, h, extra=None):
    """frames_u8: (N,h,w,3) uint8 -> ffmpeg rawvideo -> libx264 crf12."""
    cmd = [FFMPEG, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", "24", "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "12",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    if extra:
        cmd[1:1] = extra
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    try:
        assert frames_u8.shape[1] == h and frames_u8.shape[2] == w, (frames_u8.shape, w, h)
    except Exception:
        pass
    for fr in frames_u8:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", "replace")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed {rc}: {err[-1500:]}")
    print(f"[video] {out_path.name} {frames_dir_info(frames_u8)}", flush=True)


def frames_dir(n):
    return ""


def frames_shape(a):
    return a.shape


def upscale(frames, size=512):
    """(N,256,256,3) uint8 -> (N,512,512,3) bicubic，逐帧。"""
    import cv2
    out = np.empty((len(frames), size, size, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        out[i] = cv2.resize(f, (size, size), interpolation=cv2.INTER_CUBIC)
    return out


def caption_bar(width, height, lines, font_path="C:/Windows/Fonts/msyh.ttc"):
    """黑底字幕栏，返回 uint8 HWC。"""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    try:
        f1 = ImageFont.truetype(font_path, 26)
        f2 = ImageFont.trunc = None
        f2 = ImageFont.truetype(font_path, 22)
    except Exception:
        f1 = f2 = ImageFont.load_default()
    y = 6
    for text, font in lines:
        draw.text((14, y), text, font=font, fill=(235, 235, 235))
        y += 34
    return np.asarray(img)


def seg_label(seg):
    return {"sunny": "晴天", "storm": "风暴丢包15%", "recovery": "雨后恢复"}[seg]


def status_str(d, is_v3):
    if d["black"]:
        base = "黑屏"
    else:
        base = "正常"
    extra = ""
    if is_v3:
        extra = f" | RS m={d['m']}"
    return (f"{base} | PSNR {d['psnr']:.2f}dB | 通道 {d['channels_kept']}{extra}")


def build_triptych(gt512, v0512, v3512, d0, d3, fi, cap_h=88):
    """三联同屏：上 512 三画面，下 cap_h 黑底字幕栏 -> 1536 x (512+cap_h)。"""
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1536, 512 + cap_h
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(Image.fromarray(gt512), (0, 0))
    canvas.paste(Image.fromarray(v0512), (512, 0))
    canvas.paste(Image.fromarray(v3512), (1024, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    font_b = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 21)
    sec = fi / 24.0
    gi = fi // 4
    line1 = (f"时间 {sec:5.2f}s  GOP {gi:02d}/75  "
             f"丢包 {d3['physical_loss']}包  "
             f"天气 [{ {'sunny':'晴天 0%','storm':'突发风暴 15%','recovery':'雨后恢复 0%'}[d3['seg']] }]")
    line2 = (f"旧版V0 [ {status_str(d0, False)} ]     "
             f"新版V3 [ {status_str(d3, True)} ]")
    y = 512 + 6
    draw.text((16, y), line1, fill=(235, 235, 235), font=font_b)
    draw.text((16, y + 34), line2, fill=(200, 235, 205), font=font)
    # 顶部画面标签
    for x, lab, col in [(8, "原画 GT", (255, 255, 255)),
                        (520, "三轮前 V0", (255, 210, 210)),
                        (1032, "最新 V3", (210, 255, 220))]:
        draw.rectangle([x, 4, x + 168, 34], fill=(0, 0, 0))
        draw.text((x + 8, 7), lab, fill=col, font=font)
    return np.asarray(canvas)


def upscale(frames_u8):
    """(N,256,256,3) -> (N,512,512,3) bicubic。"""
    import cv2
    return np.stack([cv2.resize(f, (512, 512), interpolation=cv2.INTER_CUBIC) for f in frames_u8])


def ffmpeg_encode(rgb_frames, out_path, w, h, crf=12):
    """用 ffmpeg pipe 编码 rgb24 帧为 H.264 yuv420p mp4。"""
    import subprocess
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", "24", "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in rgb_frames:
        p.stdin.write(np.ascontiguousarray(fr).tobytes())
    p.stdin.close()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed {rc}: {out_path}")


def main():
    import json
    from pathlib import Path
    EXP = Path(__file__).resolve().parent.parent
    VID = EXP / "videos"
    VID.mkdir(exist_ok=True)
    gt = np.load(EXP / "frames/v0/gt.npy")
    r0 = np.load(EXP / "frames/v0/recon.npy")
    r3 = np.load(EXP / "frames/v3/recon.npy")
    assert gt.shape == r0.shape == r3.shape, (gt.shape, r0.shape, r3.shape)
    N = gt.shape[0]
    d0 = [json.loads(x) for x in (EXP / "detail_v0.jsonl").read_text(encoding="utf-8").splitlines()]
    d3 = [json.loads(x) for x in (EXP / "detail_v3.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(d0) == len(d3) == N // 4 == 75

    print("[vid] upscaling...", flush=True)
    gt5, r05, r35 = upscale(gt), upscale(r0), upscale(r3)

    print("[vid] 01 GT", flush=True)
    ffmpeg_encode(gt5, VID / "01_原画_GT.mp4", 512, 512)
    print("[vid] 02 V0", flush=True)
    ffmpeg_encode(r05, VID / "02_三轮前旧版_V0.mp4", 512, 512)
    print("[vid] 03 V3", flush=True)
    ffmpeg_encode(r35, VID / "03_最新优化版_V3.mp4", 512, 512)

    print("[vid] 04 triptych...", flush=True)
    tri = np.empty((N, 600, 1536, 3), dtype=np.uint8)
    for fi in range(N):
        gi = fi // 4
        tri[fi] = build_triptych(gt5[fi], r05[fi], r35[fi], d0[gi], d3[gi], fi)
    ffmpeg_encode(tri, VID / "04_三联同屏对比_左原画_中旧版_右新版.mp4", 1536, 600)

    # 盲测：随机分配 A/B，仅保留帧号水印
    rng = random.Random(20261214)
    pairs = {"A": "v0", "B": "v3"}
    if rng.random() < 0.5:
        pairs = {"A": "v3", "B": "v0"}
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 26)
    for label in ("A", "B"):
        arm = pairs[label]
        src = r05 if arm == "v0" else r35
        frames = []
        for fi, fr in enumerate(src):
            img = Image.fromarray(fr)
            draw = ImageDraw.Draw(img)
            draw.rectangle([8, 8, 150, 44], fill=(0, 0, 0))
            draw.text((14, 10), f"#{fi:03d}", fill=(255, 255, 255), font=font)
            frames.append(np.asarray(img))
        ffmpeg_encode(np.stack(frames), VID / f"blind_{label}.mp4", 512, 512)
    (VID / "blind_answer_key.txt").write_text(
        f"盲测映射（固定随机 seed=20261214）：\nblind_A.mp4 = {'V3 最新优化版' if pairs['A']=='v3' else 'V0 三轮前旧版'}\n"
        f"blind_B.mp4 = {'V3 最新优化版' if pairs['B']=='v3' else 'V0 三轮前旧版'}\n"
        "两视频仅叠加帧号水印，无版本名，便于无偏见打分。\n", encoding="utf-8")

    # 关键帧：晴天 GOP10 / 风暴救回（从实际数据动态选：V0黑屏且V3可解，通道保留最多的）/ 雨后 GOP60
    rescue = [gi for gi in range(75) if d0[gi]["black"] and not d3[gi]["black"]]
    assert rescue, "no rescue GOP found"
    rescue_gi = max(rescue, key=lambda gi: d3[gi]["channels_kept"])
    print(f"[vid] rescue GOPs={rescue} -> keyframe picks GOP{rescue_gi}", flush=True)
    picks = [("晴天", 10), ("风暴救回", rescue_gi), ("雨后恢复", 60)]
    for label, gi in picks:
        fi = gi * 4 + 1  # 该 GOP 第2帧
        strip = np.concatenate([gt5[fi], r05[fi], r35[fi]], axis=1)
        img = Image.fromarray(strip)
        draw = ImageDraw.Draw(img)
        f = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 24)
        draw.rectangle([8, 8, 260, 44], fill=(0, 0, 0))
        draw.text((14, 10), f"{label} GOP{gi}", fill=(255, 255, 255), font=f)
        draw.rectangle([520, 8, 780, 44], fill=(0, 0, 0))
        draw.text((526, 10), f"V0 {status_str(d0[gi], False)}", fill=(255, 210, 210), font=f)
        draw.rectangle([1032, 8, 1320, 44], fill=(0, 0, 0))
        draw.text((1038, 10), f"V3 {status_str(d3[gi], True)}", fill=(210, 255, 220), font=f)
        out = KEY / f"关键帧_{label}_GOP{gi:02d}.png"
        img.save(out)
        print(f"[vid] keyframe {out.name}", flush=True)

    print("[vid] ALL VIDEOS + KEYFRAMES DONE", flush=True)


if __name__ == "__main__":
    main()
