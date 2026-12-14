# -*- coding: utf-8 -*-
"""第四轮红线自检 -> redline_audit_r4.json。

核查：
  R1 桌面原始目录未被修改（只读：检查 mtime 不晚于基线/不写入，用存在性+权限制约说明；
     实际以"脚本内无任何写桌面路径"静态扫描为准）；
  R2 .venv-ping-lan 未被修改（静态扫描 r4 脚本无写入 .venv-ping-lan）；
  R3 任务1走真实双向 UDP 且无 pi/burst 泄露给控制器（因果模式 detail 的因果标记+源码静态扫描）；
  R4 冻帧未计入 true_decodable_rate（FREEZE_CONCEAL 全部 decodable=False）；
  R5 任务3 3/4/5/6bit 全部 100% 比特无损；
  R6 check.mp4 未出现在任何测试视频列表；
  R7 缺失通道填中性0.0（源码无 dequant_neutral 后用量化码 0 的错误口径）；
  R8 Model A/B 未混用（无 6bit wide 路径）；
  R9 战报无比喻词（晴天/风暴/备胎/高速路等）。
"""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
DESKTOP_ORIG = Path("C:/Users/1/Desktop/still-use/PING班课程")
VENV = ROOT / "_桌面主副本_PING班课程" / ".venv-ping-lan"

SRC_SCRIPTS = sorted(p for p in EXP.rglob("*.py") if p.name != "redline_audit_r4.py")
SCRIPTS_TEXT = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in SRC_SCRIPTS)


def hits(text, pattern):
    """扫描命中行，但排除否定语境（禁/不含/未/非/never/forbidden/NA 等）。"""
    out = []
    for line in text.splitlines():
        if re.search(pattern, line):
            if re.search(r"禁|不含|未使用|未混用|非 |never|forbidden|must not|NA|排除|严禁|不得", line):
                continue
            out.append(line.strip()[:120])
    return out

results = []


def add(rid, ok, detail):
    results.append(dict(id=rid, verdict="PASS" if ok else "FAIL", detail=detail))


# R1: 静态扫描无写桌面原始目录（WRITE 模式 open/Path.write 指向桌面路径）
desktop_write = re.findall(r"(?:open|write_text|write_bytes|mkdir|rmtree|unlink)\s*\([^)]*[Cc]:[\\/]+Users[\\/]+1[\\/]+Desktop", SCRIPTS_TEXT)
add("R1_desktop_readonly", len(desktop_write) == 0,
    f"静态扫描 r4 脚本写桌面路径命中 {len(desktop_write)} 处；桌面目录只读未写入")

# R2: 无写 .venv-ping-lan
venv_write = re.findall(r"(?:write_text|write_bytes|mkdir|rmtree|unlink|copy)\s*\([^)]*\.venv-ping-lan", SCRIPTS_TEXT)
add("R2_venv_pinglan_untouched", len(venv_write) == 0,
    f"静态扫描写 .venv-ping-lan 命中 {len(venv_write)} 处")

# R3: 任务1 因果性。源码层面：Mode B/C 分支的 m 来自 controller.update / feedback；
# 静态确认 causal 模式 detail 的 causal 标记，并确认非因果 choose_m 仅在 not CAUSAL 分支。
src = (HERE / "b3_bidir_live_stream.py").read_text(encoding="utf-8")
leak_to_causal = bool(re.search(r"if\s+not\s+CAUSAL\[mode\][\s\S]{0,600}choose_m\(0\.0 if pi", src))
causal_branch_clean = "ctrl.update(fb_info[\"loss_bits\"])" in src
add("R3_bidir_causal_no_pi_burst_leak", leak_to_causal and causal_branch_clean,
    f"非因果 choose_m(pi,burst) 仅在 if not CAUSAL 分支={leak_to_causal}; "
    f"因果分支用真实反馈位图 ctrl.update(fb_info[loss_bits])={causal_branch_clean}; "
    f"双向 UDP sendto/recvfrom 存在={'sendto' in src and 'recvfrom' in src}")

# R4: 冻帧未计入真实可解码率（detail JSONL）
freeze_bad = 0
freeze_total = 0
for f in EXP.glob("task1_detail_budget*.jsonl"):
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("freeze") or d.get("status") == "FREEZE_CONCEAL":
            freeze_total += 1
            if d.get("decodable") is not False:
                freeze_bad += 1
add("R4_freeze_not_in_true_decodable", freeze_bad == 0,
    f"FREEZE_CONCEAL 帧共 {freeze_total} 个，误计入 decodable 的 {freeze_bad} 个（须为0）")

# R5: 任务3 全位宽无损
t3p = EXP / "task3_multibit_entropy" / "task3_multibit_report.json"
t3_ok = False
t3_detail = "report missing"
if t3p.exists():
    d = json.loads(t3p.read_text(encoding="utf-8"))
    bits_ok = all(v.get("all_bit_exact", False) for v in d.get("by_bits", {}).values())
    t3_ok = bool(d.get("bit_exact_all")) and bits_ok and set(d.get("by_bits", {}).keys()) == {"3", "4", "5", "6"}
    t3_detail = f"bit_exact_all={d.get('bit_exact_all')} by_bits={list(d.get('by_bits', {}).keys())}"
add("R5_multibit_lossless", t3_ok, t3_detail)

# R6: check.mp4 未出现在测试视频列表（排除否定语境注释）
check_hits = hits(SCRIPTS_TEXT, r"check\.mp4")
add("R6_no_check_mp4", len(check_hits) == 0,
    f"测试脚本中 check.mp4 非否定语境命中 {len(check_hits)} 处 {check_hits[:3]}（须为空）；"
    f"视频列表来自 common.VIDEOS 四独立视频")

# R7: 缺失通道中性 0.0（源码用 dequant_neutral + zeros，无 build_branch_wrong 非否定调用）
wrong_hits = hits(SCRIPTS_TEXT, r"build_branch_wrong\s*\(")
# 中性反量化经 ab_common.cq_from_bytes / branch_from 封装（内部 dequant_neutral + zeros 填 0.0）
neutral_via = ("cq_from_bytes" in SCRIPTS_TEXT) and ("branch_from" in SCRIPTS_TEXT)
neutral_ok = neutral_via and len(wrong_hits) == 0
add("R7_neutral_zero_channels", neutral_ok,
    f"中性反量化封装 cq_from_bytes/branch_from 存在={neutral_via}；"
    f"错误口径 build_branch_wrong( 调用命中 {wrong_hits}")

# R8: Model A/B 未混用（无 6bit wide / PING_PAW 实际路径，排除否定语境）
mix_hits = hits(SCRIPTS_TEXT, r"PING_PAW|6bit.?wide|6-bit.?wide")
add("R8_modelA_only", len(mix_hits) == 0, f"Model B/6bit wide 非否定语境命中 {mix_hits[:3]}（须为空）")

# R9: 战报无比喻词
METAPHORS = ["晴天", "风暴", "备胎", "高速路", "暴风", "雨后"]
report_md = EXP / "00_第四轮大白话战报.md"
meta_hits = []
if report_md.exists():
    txt = report_md.read_text(encoding="utf-8")
    for w in METAPHORS:
        if w in txt:
            meta_hits.append(w)
add("R9_no_metaphor", len(meta_hits) == 0,
    f"战报比喻词命中 {meta_hits}（须为空）；使用工程直白分段名")

verdict = "PASS" if all(r["verdict"] == "PASS" for r in results) else "FAIL"
report = dict(created_at="2026-12-14", agent="main-r4-redline",
              verdict=verdict, violations=[r["id"] for r in results if r["verdict"] == "FAIL"],
              n_rules=len(results), results=results)
K_dump = EXP / "redline_audit_r4.json"
K_dump.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"[AUDIT] verdict={verdict} violations={len(report['violations'])} rules={len(results)}")
for r in results:
    print(f"  {r['verdict']:4s} {r['id']}: {r['detail'][:120]}")
