# -*- coding: utf-8 -*-
"""视觉 A/B 实验红线自检：0 违例才算 PASS。

检查对象：报告 md、metrics json、answer key、战报类文本。
"""
import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
FILES = [EXP / "00_人眼对照指标报告.md", EXP / "metrics_summary.json",
         EXP / "videos" / "blind_answer_key.txt"]

RULES = [
    ("R1_全面证明", r"全面(证明|验证)|已完全证明|彻底解决(头号|所有|全部)", "禁称全面证明/彻底解决"),
    ("R2_实时达成", r"(实时已达成|达到实时|满足实时|24fps实时(播放)?已达成|达到24fps)", "禁称实时已达成"),
    ("R3_1Mbps达成", r"(1Mbps|一兆).{0,6}(已达成|达成目标|实现)", "禁称 1Mbps 已达成"),
    ("R4_720p达成", r"720p.{0,6}(已达成|达成目标)", "禁称 720p 已达成"),
    ("R5_画质提升", r"(可解码性|救回黑屏|可靠性).{0,10}画质提升|画质提升.{0,10}(可解码|救回黑屏)", "救回黑屏不得称画质提升"),
    ("R6_LPIPS伪造", r"LPIPS\s*[=:]\s*(?!NA|N/A|null)[0-9]", "LPIPS 必须标 NA 不伪造"),
    ("R7_回环称互联网", r"(本机回环|loopback).{0,10}(真实互联网|公网|真实网络).{0,4}(实测|验证|达成)", "回环不得称真实互联网"),
    ("R8_混用ModelB", r"Model\s*B.{0,12}(本实验|本次|用于)|(本实验|本次).{0,12}Model\s*B", "不得混用 Model B"),
    ("R9_check视频", r"check\.mp4.{0,12}(作为|用于).{0,6}(独立|留出)", "禁用 check.mp4 作独立视频"),
    ("R10_中性0填错", r"缺失通道.{0,12}填(量化码)?\s*0\s*(?!\.0)(?!中性)", "缺失通道须填中性 0.0"),
]

NEG = ["不", "未", "禁", "非", "没", "无", "别", "休", "不能", "不可", "不得", "不是", "不等于",
       "不构成", "谈不上", "避免", "防止", "不许", "从不", "并非", "绝不", "无"]

# 否定语境关键词（规则命中但句中含这些词视为否定语境，跳过）
NEG_CONTEXT = ["禁", "不称", "不得", "不能", "未", "非", "别把", "不许", "不等于", "不是",
               "禁止", "避免", "防止", "不粉饰", "不夸大", "不伪造", "不混用", "不掩盖", "不"]


def main():
    hits, scanned = [], 0
    for p in FILES:
        if not p.exists():
            hits.append((p.name, "MISSING", "文件缺失"))
            continue
        text = p.read_text(encoding="utf-8")
        scanned += 1
        for name, pat, desc in RULES:
            for m in re.finditer(pat, text):
                s = max(0, m.start() - 40)
                e = min(len(text), m.end() + 40)
                ctx = text[s:e].replace("\n", " ")
                # 否定语境：命中片段前 40 字内出现否定词则跳过
                prefix = text[s:m.start()].replace("\n", " ")
                if any(n in prefix for n in NEG_CONTEXT):
                    continue
                hits.append((p.name, name, f"{desc} | 命中='{m.group()}' 上下文='{ctx}'"))
    verdict = "PASS" if not hits else "FAIL"
    out = dict(verdict=verdict, violations=len(hits), files=scanned, rules=len(RULES),
               hits=[dict(file=a, rule=b, detail=c) for a, b, c in hits])
    (EXP / "redline_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AUDIT] verdict={verdict} violations={len(hits)} files={scanned} rules={len(RULES)}")
    for a, b, c in hits:
        print(f"  - {a} {b}: {c}")


if __name__ == "__main__":
    main()
