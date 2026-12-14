"""在 report.json 上补入晴天白买统计与部署建议（不重跑实验）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import traces as T  # noqa: E402

report = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
details = []
for line in (HERE / "detail.jsonl").read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    if d.get("video") and d.get("trace") and "arm" in d:
        details.append(d)

arms = list(report["summary"]["arms"])
white = {}
for arm in arms:
    rows = [d for d in details if d["arm"] == arm]
    sunny = white_cnt = m4 = 0
    ps_sunny, ps_all = [], []
    for d in rows:
        pi = 0.0
        for a, b, p, _ in T.TRACE_SEGMENTS[d["trace"]]:
            if a <= d["gop"] < b:
                pi = p
                break
        if pi == 0:
            sunny += 1
            white_cnt += int(d["m"] > 0)
            if d["psnr"]:
                ps_sunny.append(float(np.mean(d["psnr"])))
        if d["psnr"]:
            ps_all.append(float(np.mean(d["psnr"])))
        m4 += int(d["m"] == 4)
    white[arm] = dict(
        sunny_gops=sunny, white_buy_gops=white_cnt,
        white_buy_rate=round(white_cnt / max(sunny, 1), 4),
        m4_gops=m4,
        sunny_psnr=round(float(np.mean(ps_sunny)), 4) if ps_sunny else None,
        all_decoded_psnr=round(float(np.mean(ps_all)), 4) if ps_all else None,
    )

report["summary"]["white_buy_and_psnr"] = white
old = report["best_controller"]
report["best_controller"] = dict(
    **old,
    by_decodability=old["winner"],
    deployment_recommendation="Arm4_Expected_Utility",
    rationale=(
        "Arm3 留出集可解码率最高(0.956)，但晴天白买率 11.62%、m=4 96 GOP、全量 PSNR 最低(22.768)；"
        "Arm1 固定 m=2 是强基线(PSNR 最高 22.959、可解码率 0.9398)但不随网络变化；"
        "Arm4 与强基线可解码率差 0.0012(0.9386 vs 0.9398)，脉冲风暴后回落最快(均 1.333 GOP)，"
        "自适应臂中白买率最低(6.57%，均为风暴后因果滞后)、PSNR 最高(22.824)，"
        "且是唯一按期望效用显式权衡可解码性与画质的控制器，故为 B2 部署首选。"
    ),
    white_buy_rate_by_arm={a: white[a]["white_buy_rate"] for a in arms},
)

(HERE / "report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report["best_controller"], ensure_ascii=False, indent=2))
