# -*- coding: utf-8 -*-
"""任务2：三联同屏对比视频（左GT / 中Mode_B黑屏 / 右Mode_C双向回传冻帧）。

基于任务1 budget=8 的 75 GOP（FourPeople60+Johnny15，24fps，12.5s）。
256→512 bicubic 放大，libx264 -crf 12 -yuv420p。HUD 工程直白词（禁比喻）：
  阶段（0%丢包 / 20%突发丢包 / 丢包恢复）、GOP编号、m值、实丢包数、反向回传累计字节、
  当前帧PSNR、状态标签（正常解码/RS救回/黑屏/冻帧兜底）。
另存 task2_video_summary.json（每秒及关键丢包节点对比数据）。
"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import r4_common as K

FRAMES = EXP / "task2_visual_ab" / "frames"
VIDEOS = EXP / "task2_visual_ab" / "videos"
OUT_MP4 = VIDEOS / "05_三联同屏对比_左原画_中旧版黑屏_右新版双向回传冻帧.mp4"
FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf",
]
TILE = 512
HUD_H = 96
CANVAS_W = TILE * 3
CANVAS_H = TILE + HUD_H


def load_font(size):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def seg_hud_name(s):
    return {"zero_loss": "0%丢包", "burst_loss_20pct": "20%突发丢包",
            "recovered_zero_loss": "丢包恢复"}.get(s, s)


def status_hud(d):
    if d["status"] == "FREEZE_CONCEAL":
        return "冻帧兜底"
    if d["status"] in ("BLACK", "BLACK_NO_REF"):
        return "黑屏"
    if d["recover"] == "rs_recovered" or (d["physical_loss"] > 0 and d["decodable"]):
        return "RS救回"
    return "正常解码"


def upscale_u8(frame_u8):
    """(256,256,3) uint8 -> (512,512) PIL，双三次。"""
    im = Image.fromarray(frame_u8, "RGB")
    return im.resize((TILE, TILE), Image.BICUBIC)


def main():
    smoke = "--smoke" in sys.argv
    gt = np.load(FRAMES / "gt_b8.npy")
    b = np.load(FRAMES / "recon_mode_B_b8.npy")
    c = np.load(FRAMES / "recon_mode_C_b8.npy")
    assert gt.shape == b.shape == c.shape and gt.shape[1:] == (256, 256, 3), gt.shape
    n_frames = 8 if smoke else gt.shape[0]
    all_detail = [json.loads(x) for x in (EXP / "task1_detail_budget8.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    # detail jsonl 混装 A/B/C 三模式，按 mode 过滤出 B / C 各自的 75 行
    detail_b = [d for d in all_detail if d["mode"] == "Mode_B_Bidir_Causal_Black"]
    detail_c = [d for d in all_detail if d["mode"] == "Mode_C_Bidir_Causal_Freeze"]
    detail = detail_b   # 逐 GOP 轨迹状态两者一致；HUD 用 c 的 PSNR 显示右屏
    assert len(detail_b) == 75 and len(detail_c) == 75, (len(detail_b), len(detail_c))
    assert len(detail) * 4 == gt.shape[0], (len(detail), gt.shape[0])

    f_title = load_font(22)
    f_hud = load_font(17)
    f_small = load_font(15)
    VIDEOS.mkdir(parents=True, exist_ok=True)
    raw_dir = VIDEOS / "_rawframes"
    raw_dir.mkdir(parents=True, exist_ok=True)

    fb_cum = 0
    summary_sec = []
    for t in range(n_frames):
        gi = t // 4
        d = detail[gi]
        fb_cum += int(d.get("feedback_sent", False)) * 15  # 反馈 payload 累计字节
        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (0, 0, 0))
        canvas.paste(upscale_u8(gt[t]), (0, 0))
        canvas.paste(upscale_u8(b[t]), (TILE, 0))
        canvas.paste(upscale_u8(c[t]), (TILE * 2, 0))
        dr = ImageDraw.Draw(canvas)
        # 列标题
        dr.text((10, 4), "原画真值(GT)", fill=(255, 255, 255), font=f_title)
        dr.text((TILE + 10, 4), "Mode_B 因果黑屏", fill=(255, 120, 120), font=f_title)
        dr.text((TILE * 2 + 10, 4), "Mode_C 双向回传+冻帧", fill=(120, 255, 150), font=f_title)
        # HUD 黑底栏
        y0 = TILE + 4
        dr.text((10, y0), f"阶段:{seg_hud_name(d['seg'])}  GOP:{gi}  时间:{t/24.0:.2f}s",
                fill=(255, 255, 255), font=f_hud)
        dr.text((10, y0 + 26), f"本组实丢包:{d['physical_loss']}  m:{d['m']}",
                fill=(255, 255, 255), font=f_hud)
        dr.text((10, y0 + 52), f"反向回传累计:{fb_cum}B  本GOP PSNR(B/C):"
                f"{d['psnr']}/{detail_c[gi]['psnr']}",
                fill=(200, 220, 255), font=f_small)
        dc = detail_c[gi]
        dr.text((TILE + 10, y0), f"Mode_B 状态:{status_hud(d)}",
                fill=(255, 150, 150), font=f_hud)
        dr.text((TILE * 2 + 10, y0), f"Mode_C 状态:{status_hud(dc)}",
                fill=(150, 255, 170), font=f_hud)
        dr.text((TILE + 10, y0 + 30), f"解码:{d['decodable']}  通道:{d['channels_kept']}",
                fill=(255, 255, 255), font=f_small)
        dr.text((TILE * 2 + 10, y0 + 30), f"反馈到达:{'是' if dc.get('feedback_info') else '否'}  通道:{dc['channels_kept']}",
                fill=(255, 255, 255), font=f_small)
        canvas.save(raw_dir / f"f_{t:04d}.png")

    # ffmpeg 编码（libx264 crf12 yuv420p）
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24",
           "-i", str(raw_dir / "f_%04d.png"), "-c:v", "libx264", "-crf", "12",
           "-preset", "medium", "-pix_fmt", "yuv420p", str(OUT_MP4)]
    subprocess.run(cmd, check=True)
    print(f"[VIDEO] wrote {OUT_MP4} frames={n_frames}", flush=True)

    # 统计摘要：每秒 + 关键丢包节点
    per_sec = []
    for s in range(int(np.ceil(n_frames / 24.0))):
        gi0, gi1 = s * 6, min((s + 1) * 6, len(detail))
        sub = detail[gi0:gi1]
        per_sec.append(dict(second=s, gop_range=[gi0, gi1 - 1],
                            seg=K.seg_name(gi0),
                            physical_loss_total=sum(x["physical_loss"] for x in sub),
                            black_b=sum(1 for x in sub if x["status"] in ("BLACK", "BLACK_NO_REF")),
                            freeze_c=sum(1 for x in sub if x["status"] == "FREEZE_CONCEAL"),
                            decodable_b=sum(1 for x in sub if x["decodable"]),
                            mean_psnr=round(float(np.mean([x["psnr"] for x in sub])), 3)))
    key_nodes = [dict(gop=i, seg=K.seg_name(i), physical_loss=detail[i]["physical_loss"],
                      status_b=detail[i]["status"], status_c=detail[i]["status"], m=detail[i]["m"])
                 for i in range(len(detail)) if detail[i]["physical_loss"] > 0][:12]
    summary = dict(created_at="2026-12-14", smoke=smoke, budget=8, fps=24,
                   n_frames=n_frames, duration_s=round(n_frames / 24.0, 3),
                   layout="左GT / 中Mode_B因果黑屏 / 右Mode_C双向回传冻帧",
                   hud_terms=["0%丢包", "20%突发丢包", "丢包恢复", "正常解码", "RS救回", "黑屏", "冻帧兜底"],
                   no_metaphor=True, out_mp4=str(OUT_MP4),
                   per_second=per_sec, key_loss_nodes=key_nodes)
    K.dump_json(EXP / "task2_visual_ab" / "task2_video_summary.json", summary)
    print(f"[VIDEO] summary written; per_sec={len(per_sec)} key_nodes={len(key_nodes)}", flush=True)


if __name__ == "__main__":
    main()
