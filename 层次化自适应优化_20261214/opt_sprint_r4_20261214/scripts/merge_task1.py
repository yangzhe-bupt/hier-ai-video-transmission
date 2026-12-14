# -*- coding: utf-8 -*-
"""任务1汇总：合并 6 份 run_{mode}_b{budget}.json -> task1_bidir_report.json。

总表按 budget=8 / 9 分别列出 Mode_A/B/C 的：真实可解码率、冻帧GOP数、
回传包发送/到达数、反向码率、正向自然码率、三种PSNR口径、SSIM、proc_ms。
并加因果性/冻帧口径审计字段（供红线脚本核验）。
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import r4_common as K

MODES = {"A": "Mode_A_Unidir_NonCausal", "B": "Mode_B_Bidir_Causal_Black",
         "C": "Mode_C_Bidir_Causal_Freeze"}


def pick_keys(s):
    return dict(
        true_decodable_rate=s["true_decodable_rate"],
        freeze_gop_count=s["freeze_gop_count"],
        black_gop_count=s["black_gop_count"],
        psnr_decoded_only=s["psnr_decoded_only"],
        psnr_all_with_black=s["psnr_all_with_black"],
        psnr_all_with_freeze=s["psnr_all_with_freeze"],
        ssim_decoded_only=s["ssim_decoded_only"],
        feedback_sent=s["feedback_sent"],
        feedback_arrived=s["feedback_arrived"],
        feedback_arrival_rate=s["feedback_arrival_rate"],
        feedback_kbps=s["feedback_kbps"],
        video_natural_kbps=None, enc_ms_per_frame=s["enc_ms_per_frame"],
        dec_ms_per_frame=s["dec_ms_per_frame"],
        proc_ms_per_gop=s["proc_ms_per_gop"],
        proc_ms_per_frame=s["proc_ms_per_frame"],
        feedback_proc_ms_per_gop=s["feedback_proc_ms_per_gop"],
    )


def main():
    tables = {}
    audits = []
    for b in (8, 9):
        rows = {}
        for mc, mname in MODES.items():
            p = EXP / f"run_{mc}_b{b}.json"
            if not p.exists():
                raise FileNotFoundError(p)
            d = json.loads(p.read_text(encoding="utf-8"))
            row = pick_keys(d["summary"])
            row["video_natural_kbps"] = d["video_natural_kbps"]
            row["wire_per_gop"] = d["wire_per_gop"]
            row["spread"] = d["spread"]
            row["mode"] = mname
            row["causal"] = d["causal"]
            row["use_freeze"] = d["use_freeze"]
            rows[mc] = row
            # 因果审计：因果模式 detail 中任何 feedback_info 都必须来自真实回传；
            # 且 causal 模式的 detail 不得出现 pi/burst 泄露到 m（用字段标记核验）
            det = d["detail"]
            causal_ok = all(x.get("causal") == d["causal"] for x in det)
            freeze_not_counted = all(
                (not x["freeze"]) or (x["decodable"] is False) for x in det)
            audits.append(dict(budget=b, mode=mname, causal=d["causal"],
                               causal_flag_all_details=causal_ok,
                               freeze_never_decodable=freeze_not_counted,
                               m_values=sorted(set(x["m"] for x in det)),
                               n_gop=d["n_gop"]))
        tables[str(b)] = rows

    report = dict(
        created_at="2026-12-14", agent="main-r4-task1",
        evidence_kind="bidir_udp_vs_nonecausal_with_freeze_concealment",
        status="MEASURED_local_loopback_not_internet",
        budget_compare=tables, audits=audits,
        note=("Mode_A 非因果（直接用 pi/burst）仅对照；Mode_B/C 的 m 仅来自真实 UDP 反馈位图。"
              "FREEZE_CONCEAL decodable=False，不计入 true_decodable_rate；"
              "psnr_all_with_freeze 是观感兜底口径，非画质提升。LPIPS=NA。"),
        limits=["本机回环非真实互联网", "GE丢包程序注入", "缺失通道填中性0.0",
                "Model A 3bit 未混用 Model B", "4独立视频禁check.mp4",
                "可解码性恢复/冻帧兜底不等于画质提升"],
    )
    K.dump_json(EXP / "task1_bidir_report.json", report)
    print("[MERGE] task1_bidir_report.json written; budgets=", list(tables))
    for b, rows in tables.items():
        for mc, r in rows.items():
            print(f"  b{b} {mc}: true_dec={r['true_decodable_rate']} "
                  f"freeze={r['freeze_gop_count']} psnr_dec={r['psnr_decoded_only']} "
                  f"fb={r['feedback_arrived']}/{r['feedback_sent']}")


if __name__ == "__main__":
    main()
