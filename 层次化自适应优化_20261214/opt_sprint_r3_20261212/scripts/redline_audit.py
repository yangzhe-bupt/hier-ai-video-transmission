# -*- coding: utf-8 -*-
"""第三轮红线自检：扫描本轮所有报告与战报，检查证据纪律违例。"""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path("E:/PING_6G_AI_Codec_20261209/opt_sprint_r3_20261212")
WAR_REPORT = ROOT / "00_第三轮大白话优化战报.md"

# (规则名, 违例正则, 说明)
RULES = [
    ("R1_全面证明", r"全面(证明|验证)|已完全证明|彻底解决(头号|所有|全部)", "禁称全面证明/彻底解决"),
    ("R2_实时达成", r"实时(已|已经)?达成|已实现实时|满足实时(要求|指标)", "禁称实时已达成"),
    ("R3_1Mbps达成", r"(已|实现了?).{0,4}1Mbps(视频)?(达成|目标)", "禁称1Mbps已达成"),
    ("R4_720p达成", r"720p.{0,6}(达成|已实现)", "禁称720p已达成"),
    ("R5_画质提升措辞", r"救回.{0,8}画质提升|黑屏.{0,8}画质提升|可解码性恢复.{0,4}画质提升|多救.{0,6}画质提升", "救回黑屏只能称可解码性恢复"),
    ("R6_LPIPS伪造", r"LPIPS\s*[:=]\s*0?\.\d", "LPIPS 必须为 NA，不得给数值"),
    ("R7_BF16严格无损", r"BF16.{0,10}严格无损|BF16.{0,6}无损(画质|替代)", "BF16 是准无损档，不得称严格无损"),
    ("R8_压缩称画质提升", r"(压缩|熵编码|无损).{0,6}画质提升", "零画质损失压缩只能说省码率，非画质提升"),
    ("R9_回环称互联网", r"(本机回环|loopback).{0,8}(真实互联网|真实网络|公网).{0,4}(验证|实测|达成)", "本机回环不得称真实互联网实测"),
    ("R10_编码器ONNX称画质提升", r"编码器.{0,8}ONNX.{0,8}画质提升|ONNX.{0,8}编码.{0,6}画质提升", "编码器导出只提速，不称画质提升"),
]

NEG = ("禁", "不称", "不能称", "不能说", "未", "严禁", "不得", "否", "没", "≠", "不是", "两回事", "非画质", "放弃", "冒充", "不能当", "非实时")


def main():
    files = []
    if WAR_REPORT.exists():
        files.append(WAR_REPORT)
    files += sorted(ROOT.glob("sub*/report.json"))
    files += sorted((ROOT / "b1_enc_dec_speed").glob("*.json"))
    files += sorted((ROOT / "b2_live_streaming_udp").glob("*.json"))
    audit_items = []
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        for name, pat, desc in RULES:
            hits = list(re.finditer(pat, txt))
            real = []
            for h in hits:
                ctx = txt[max(0, h.start() - 45):h.end() + 45]
                if any(neg in ctx for neg in NEG):
                    continue
                real.append(h.group())
            if real:
                audit_items.append(dict(file=str(f.relative_to(ROOT)), rule=name,
                                        desc=desc, hits=real[:3]))
    report = dict(
        agent="main-combo-r3-redline", created_at="2026-12-12",
        files_scanned=[str(f.relative_to(ROOT)) for f in files],
        rules=len(RULES), violations=len(audit_items), items=audit_items,
        verdict="PASS" if not audit_items else "REVIEW",
        note="否定语境命中不计违例；数值前后对比与限定条件保留；战报纳入扫描",
    )
    (ROOT / "scripts" / "redline_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[AUDIT] verdict={report['verdict']} violations={report['violations']} "
          f"files={len(files)} rules={len(RULES)}")
    for it in audit_items:
        print("  ", it["file"], it["rule"], it["hits"])


if __name__ == "__main__":
    main()
