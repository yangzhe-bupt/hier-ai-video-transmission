"""红线自检：扫描本轮所有报告与战报，检查证据纪律违例。"""
from __future__ import annotations
import json, re, hashlib
from pathlib import Path

ROOT = Path("E:/PING_6G_AI_Codec_20261209/opt_sprint_20261211")
HANDOVER = ROOT / "00_大白话优化战报.md"

# (规则名, 违例正则, 说明)
RULES = [
    ("R1_全面证明", r"全面(证明|验证)|已完全证明|彻底解决", "禁称全面证明/彻底解决"),
    ("R2_实时达成", r"实时(已|已经)?达成|已实现实时|满足实时(要求|指标)", "禁称实时已达成"),
    ("R3_1Mbps达成", r"(已|实现了?).{0,4}1Mbps(视频)?(达成|达成|目标)", "禁称1Mbps已达成"),
    ("R4_720p达成", r"720p.{0,6}(达成|已实现)", "禁称720p已达成"),
    ("R5_画质提升措辞", r"救回.{0,6}画质提升|黑屏.{0,6}画质提升|可解码性恢复.{0,4}画质提升", "救回黑屏只能称可解码性恢复"),
    ("R6_LPIPS伪造", r"LPIPS\s*[:=]\s*0?\.\d", "LPIPS 必须为 NA，不得给数值"),
]

def main():
    files = [HANDOVER]
    files += sorted(ROOT.glob("sub*/report.json"))
    files += sorted((ROOT / "final_combo").glob("*.json"))
    audit_items = []
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        for name, pat, desc in RULES:
            hits = list(re.finditer(pat, txt))
            # 规则定义/否定语境（含"禁""不""未""不能"）附近不计为违例
            real = []
            for h in hits:
                ctx = txt[max(0, h.start()-40):h.end()+40]
                if any(neg in ctx for neg in ("禁", "不称", "不能称", "不能说", "未", "严禁", "不得", "否", "没", "≠", "不是", "两回事")):
                    continue
                real.append(h.group())
            if real:
                audit_items.append(dict(file=str(f.relative_to(ROOT)), rule=name,
                                        desc=desc, hits=real[:3]))
    report = dict(
        agent="main-combo-redline", created_at="2026-12-11",
        files_scanned=[str(f.relative_to(ROOT)) for f in files],
        rules=len(RULES), violations=len(audit_items), items=audit_items,
        verdict="PASS" if not audit_items else "REVIEW",
        note="否定语境（禁/不/未/严禁/不得/否/没）命中不计违例；数值前后对比与限定条件保留",
    )
    (ROOT / "final_combo" / "redline_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[AUDIT] verdict={report['verdict']} violations={report['violations']} "
          f"files={len(files)} rules={len(RULES)}")
    for it in audit_items:
        print("  ", it["file"], it["rule"], it["hits"])

if __name__ == "__main__":
    main()
