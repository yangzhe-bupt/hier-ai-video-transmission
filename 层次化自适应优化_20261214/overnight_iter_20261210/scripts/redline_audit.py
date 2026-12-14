"""Phase 4 红线自检：自动扫描所有输出 JSON/MD/JSONL/CSV 的 7 条红线违例。

红线：
  R1 禁称"层次化已全面证明/全面证明"
  R2 禁称"1 Mbps / 实时 / 720p 已达成"（除非带否定/未达成限定）
  R3 黑屏恢复只能称"可解码性恢复"，禁称"画质提升"（除非明确否定）
  R4 禁把 SEVC 数值外推到 Common32/Model A；禁把 Model A 3bit 与 Model B 6bit 相减
  R5 METH-01：禁伪造"≥5 seed/推理 seed"；seed 只能用于网络轨迹
  R6 METH-02：禁出现缺失通道填 -1/量化码0 当作正确口径（除非在"错误口径/反例"上下文）
  R7 Q1-03：禁把 check.mp4 当独立视频（除非在"剔除/副本"上下文）

扫描策略：关键词正则 + 上下文白名单（含 否定词/限定词/反例标记 的行不判违例）。
输出 handover/04_红线自检报告.json。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

BASE = C.BASE

# (id, 违例正则, 上下文豁免正则)
RULES = [
    ("R1", r"层次化(已)?全面证明|层次化(已经)?完全证明|全面证明层次化",
     r"禁|不(可|能|得|应)|未|严禁|否定|反对|不可称"),
    ("R2", r"(1\s*Mbps|1Mbps|实时|720p)\s*(已达成|已实现|已达到|已经达成)",
     r"未|禁|不(可|能|得|应)|否|尚未|不能称|不可称|当前否决|far from|not.*achieved|未达"),
    ("R3", r"画质提升|画质改善",
     r"严禁|不可|不是|非|仅.*可解码|可解码性|黑屏|冻结|baseline|不等于|不称|禁称|NOT quality|恢复"),
    ("R4", r"SEVC.*(Common32|Model\s*A|模型A)|(Common32|Model\s*A|模型A).*SEVC|10(\.\d+)?\s*Mbps.*减.*1\s*Mbps",
     r"不可|禁|不(能|可|得)|勿|严|外推|混用|澄清|伪问题|NOT|不同模型"),
    ("R5", r"[≥>=]\s*5\s*(个)?\s*(推理)?seed|5\s*seed|五个seed|五组seed",
     r"禁|不(可|能|得|应)|未|伪造|反例|不可伪造|不是|non.?variation"),
    ("R6", r"填\s*-1|填.*量化码\s*0|缺失通道.{0,6}-1",
     r"错误|反例|错误口径|禁止|不可|严禁|METH-02|中性|不要|won|wrong|counterexample|negative|guard"),
    ("R7", r"check\.mp4.{0,30}(独立|第\s*5|第五)|(独立|第\s*5|第五).{0,30}check\.mp4",
     r"剔除|副本|同哈希|不可|禁|不是|不能|禁止|已剔除|不得"),
]

EXT = (".json", ".md", ".jsonl", ".csv", ".txt")


def scan_file(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return []
    findings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for rid, pat, exempt in RULES:
            for m in re.finditer(pat, line, re.IGNORECASE):
                # 上下文豁免：整行含豁免词则不判违例
                if re.search(exempt, line, re.IGNORECASE):
                    continue
                findings.append(dict(rule=rid, file=str(path.relative_to(BASE)),
                                     line=lineno, matched=m.group(0),
                                     excerpt=line[:200]))
    return findings


def main():
    findings = []
    files_scanned = 0
    for p in BASE.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXT:
            rel = str(p.relative_to(BASE)).replace("\\", "/")
            # 跳过缓存与审计报告自身（报告内嵌规则 pattern，含违例关键词，属自指误报）
            if "data/cache" in rel or rel.endswith("04_红线自检报告.json"):
                continue
            files_scanned += 1
            findings.extend(scan_file(p))

    # 额外结构检查：best_layering_config 是否存在且 decision 合法
    structural = {}
    blc = BASE / "reports/best_layering_config.json"
    if blc.exists():
        cfg = C.load_json(blc)
        structural["best_layering_decision"] = cfg.get("decision")
        structural["best_layering_order"] = cfg.get("best_order")
    # 关键产物存在性
    required = [
        "reports/guard_tests_report.json", "reports/phase1_criteria_report.json",
        "reports/phase1_rd_scan.json", "reports/best_layering_config.json",
        "reports/phase2_four_arm.json", "reports/phase3_udp_bills.json",
        "reports/phase3_decode_profile.json",
    ]
    structural["required_artifacts"] = {f: (BASE / f).exists() for f in required}

    report = dict(
        evidence_kind="redline_self_audit",
        rules={rid: dict(pattern=pat, exemption=exempt) for rid, pat, exempt in RULES},
        files_scanned=files_scanned,
        violations=findings,
        violation_count=len(findings),
        verdict="PASS" if len(findings) == 0 else "NEEDS_REVIEW",
        structural=structural,
        note="context whitelist excludes negation/explicit counterexample lines; manual review advised for flagged items",
    )
    C.dump_json(BASE / "handover/04_红线自检报告.json", report)
    print(json.dumps(dict(verdict=report["verdict"], files_scanned=files_scanned,
                          violations=findings[:20], structural=structural),
                     ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
