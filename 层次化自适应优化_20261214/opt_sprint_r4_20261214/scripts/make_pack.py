# -*- coding: utf-8 -*-
"""第四轮验收打包：按前几轮精简规范，只纳入战报/JSON/核心脚本/红线，排除大帧/视频。

视频 05_三联同屏...mp4 单独放 task2_visual_ab/，不进 zip。
"""
from __future__ import annotations
import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
OUT = ROOT / "Gemini验收包_第四轮双向回传与GPU体检_20261214.zip"

# 纳入 zip 的文件（相对 EXP）
INCLUDE = [
    "00_第四轮大白话战报.md",
    "trace_meta.json",
    "loss_trace_b8.json", "loss_trace_b9.json",
    "task1_bidir_report.json",
    "task1_detail_budget8.jsonl", "task1_detail_budget9.jsonl",
    "task2_visual_ab/task2_video_summary.json",
    "task3_multibit_entropy/task3_multibit_report.json",
    "task4_gpu_check/gpu_hardware.json",
    "task4_gpu_check/gpu_setup_status.json",
    "task4_gpu_check/task4_gpu_bench_report.json",
    "redline_audit_r4.json",
    "manifest_sha256.csv",
    "scripts/b3_bidir_live_stream.py",
    "scripts/r4_common.py",
    "scripts/design_trace.py",
    "scripts/merge_task1.py",
    "scripts/make_task2_video.py",
    "scripts/redline_audit_r4.py",
    "task3_multibit_entropy/entropy_v3_multibit.py",
    "task3_multibit_entropy/bench_multibit_entropy.py",
]


def main():
    files = []
    for rel in INCLUDE:
        p = EXP / rel
        if p.exists():
            files.append((rel, p))
        else:
            print(f"[PACK] SKIP missing: {rel}")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel, p in files:
            z.write(p, f"r4_20261214/{rel}")
    bad = zipfile.ZipFile(OUT).testzip()
    print(f"[PACK] FILES={len(files)} BYTES={OUT.stat().st_size} ZIP={OUT.name}")
    print(f"[PACK] integrity bad={bad}")


if __name__ == "__main__":
    main()
