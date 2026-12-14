# -*- coding: utf-8 -*-
"""打包视觉 A/B 验收包：含对比视频 + 关键帧 + 报告 + 脚本 + 清单，排除大 npy/onnx。"""
import zipfile
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
OUT = EXP.parent / "Gemini验收包_视觉AB对照_20261214.zip"

include = []
# 报告与清单
for p in [EXP / "00_人眼对照指标报告.md", EXP / "metrics_summary.json",
          EXP / "redline_audit.json", EXP / "loss_trace.json", EXP / "manifest_sha256.csv",
          EXP / "report_v0.json", EXP / "report_v3.json",
          EXP / "detail_v0.jsonl", EXP / "detail_v3.jsonl"]:
    if p.exists():
        include.append(p)
# 视频
for p in sorted((EXP / "videos").iterdir()):
    if p.is_file():
        include.append(p)
# 关键帧
for p in sorted((EXP / "keyframes").iterdir()):
    if p.is_file():
        include.append(p)
# 脚本
for p in sorted((EXP / "scripts").glob("*.py")):
    include.append(p)

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in include:
        z.write(p, str(p.relative_to(EXP.parent)))
with zipfile.ZipFile(OUT) as z:
    bad = z.testzip()
    print(f"ZIP: {OUT.name} {OUT.stat().st_size}B entries={len(z.namelist())} bad={bad}")
