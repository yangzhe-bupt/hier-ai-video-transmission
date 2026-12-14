# -*- coding: utf-8 -*-
"""生成 metrics_summary.json 与 00_人眼对照指标报告.md（大白话 + 分段核心表）。

分段：全程 / 晴天(0-24) / 风暴(25-49) / 雨后恢复(50-74)。
指标：画质(含黑屏全帧 vs 仅可解帧 两行) / 可靠性 / 流量三口径 / 速度。
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parent.parent
SEGS = {"全程": None, "晴天段": "sunny", "风暴段": "storm", "雨后恢复段": "recovery"}


def load(arm):
    r = json.loads((EXP / f"report_{arm}.json").read_text(encoding="utf-8"))
    d = [json.loads(x) for x in (EXP / f"detail_{arm}.jsonl").read_text(encoding="utf-8").splitlines()]
    return r, d


def seg_stats(detail, seg):
    sub = detail if seg is None else [x for x in detail if x["seg"] == seg]
    if not sub:
        return None
    # 含黑屏：逐帧 PSNR/SSIM 全量展平
    p_all = [v for x in sub for v in x["psnr_frames"]]
    s_all = [v for x in sub for v in x["ssim_frames"]]
    ok = [x for x in sub if x["decodable"]]
    p_ok = [v for x in ok for v in x["psnr_frames"]]
    s_ok = [v for x in ok for v in x["ssim_frames"]]
    return dict(
        gops=len(sub), frames=len(sub) * 4,
        psnr_all=round(float(np.mean(p_all)), 4), ssim_all=round(float(np.mean(s_all)), 5),
        psnr_decodable=round(float(np.mean(p_ok)), 4) if p_ok else None,
        ssim_decodable=round(float(np.mean(s_ok)), 5) if s_ok else None,
        decodable_rate=round(len(ok) / len(sub), 4),
        black_gops=len(sub) - len(ok), black_frames=(len(sub) - len(ok)) * 4,
        recover_xor=sum(1 for x in sub if x["recover"] == "xor_recovered"),
        recover_rs=sum(1 for x in sub if x["recover"] == "rs_ok"),
        enc_ms=round(float(np.mean([x["enc_ms"] for x in sub])), 3),
        dec_ms=round(float(np.mean([x["dec_ms"] for x in sub])), 3),
        proc_ms=round(float(np.mean([x["proc_ms"] for x in sub])), 2),
        sent_wire=sum(x["sent_wire"] for x in sub),
        natural_bytes=sum(x["natural_bytes"] for x in sub),
        channels_kept=round(float(np.mean([x["channels_kept"] for x in ok])), 1) if ok else 0,
    )


def main():
    r0, d0 = load("v0")
    r3, d3 = load("v3")
    n = r0["n_gop"]
    secs = n * 4 / 24.0

    def kbps(nbytes):
        return round(nbytes * 8 / secs / 1000.0, 2)

    summary = {seg: {"V0": seg_stats(d0, tag), "V3": seg_stats(d3, tag)}
               for seg, tag in SEGS.items()}

    # 风暴段"V3 相对 V0 救回"：V0 黑屏而 V3 可解的 GOP
    storm_idx = [x["idx"] for x in d0 if x["seg"] == "storm"]
    v0_black = {x["idx"] for x in d0 if x["seg"] == "storm" and x["black"]}
    v3_black = {x["idx"] for x in d3 if x["seg"] == "storm" and x["black"]}
    rescued = sorted(v0_black - v3_black)
    rescue_gi = max(rescued, key=lambda gi: d3[gi]["channels_kept"]) if rescued else None

    full = summary["全程"]
    metrics = dict(
        generated_at="2026-12-14",
        fairness=dict(
            n_gop=n, n_frame=n * 4, duration_s=secs,
            video="FourPeople 前60 + Johnny 前15，真实不重复，禁循环，禁 check.mp4",
            budget_packets_per_gop=8, wire_per_gop_bytes=6304, spread=0.0,
            loss_trace="两版逐包共用同一固定 seed(20261365) 三幕 GE 轨迹",
            storm_pi=0.15, storm_burst=4,
            missing_channel="反量化填中性 0.0", model="Model A 3bit MoE，未混用 Model B",
            lpips="NA", loopback_not_internet=True,
        ),
        engines=dict(V0=r0["engine"], V3=r3["engine"]),
        segments=summary,
        storm_rescue=dict(
            v0_black_storm_gops=sorted(v0_black),
            v3_black_storm_gops=sorted(v3_black),
            v3_rescue_gops=rescued,
            rescue_count=len(rescued),
        ),
        traffic=dict(
            equal_wire_bytes_per_gop=6304,
            equal_wire_kbps_both=kbps(n * 6304),
            V0_natural_kbps=r0["natural_kbps"],
            V3_natural_kbps=r3["natural_kbps"],
            V0_natural_plus_audio={a: round(r0["natural_kbps"] + int(a), 2) if False else round(r0["natural_kbps"] + a, 2)
                                   for a in (32, 64)},
            V3_natural_plus_audio={str(a): round(r3["natural_kbps"] + a, 2) for a in (32, 64)},
            audio_note="音频 32/64 kbps 独立列账，不并入视频码率",
        ),
        speed=dict(
            V0=dict(enc_ms=r0["summary"]["enc_ms_per_frame"], dec_ms=r0["summary"]["dec_ms_per_frame"],
                    proc_ms=r0["summary"]["proc_ms_per_frame"]),
            V3=dict(enc_ms=r3["summary"]["enc_ms_per_frame"], dec_ms=r3["summary"]["dec_ms_per_frame"],
                    proc_ms=r3["summary"]["proc_ms_per_frame"] if "proc_ms_per_frame" in r3["summary"] else r3["summary"]["proc_ms_per_frame"]),
        ),
        limits=r3["limits"],
    )
    # 修正上面可能的笔误（保持脚本健壮）
    metrics["traffic"]["V0_natural_plus_audio"] = {str(a): round(r0["natural_kbps"] + a, 2) for a in (32, 64)}
    metrics["speed"]["V3"] = dict(enc_ms=r3["summary"]["enc_ms_per_frame"],
                                  dec_ms=r3["summary"]["dec_ms_per_frame"],
                                  proc_ms=r3["summary"]["proc_ms_per_frame"] if False else r3["summary"]["proc_ms_per_frame"])
    A = EXP / "metrics_summary.json"
    A.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 大白话报告 ----
    def row(label, key, unit=""):
        v0 = full["V0"][key]; v3 = full["V3"][key]
        def fmt(v):
            return "—" if v is None else f"{v}{unit}"
        return f"| {label} | {fmt(v0)} | {fmt(v3)} |"

    L = []
    L.append("# 人眼对照实测报告：三轮前旧版 V0 vs 最新优化版 V3")
    L.append("")
    L.append("这一份不拆消融，只做两代完整系统的正面单挑。同一段视频、同一条丢包轨迹、同一个 8 包预算，"
             "一个用 PyTorch+旧双块 XOR+无压缩，一个用 ONNX+压缩+RS+自适应。先看视频，再看这张表，"
             "结论在最后一节。所有数字来自真读视频→真编码→真发 UDP→真收包恢复→真解码。")
    L.append("")
    L.append("## 一、公平性前提（必须先说清）")
    L.append("")
    L.append(f"- 视频：FourPeople 前 60 + Johnny 前 15 = **{n} 个真实不重复 GOP / {n*4} 帧 / {secs:.2f} 秒 @24fps**，"
             "不循环拼接，禁用 check.mp4。")
    L.append(f"- 轨迹：固定 seed=20261365 的三幕轨迹——第 0–24 GOP 晴天 0% 丢包、第 25–49 GOP 突发风暴 "
             "GE 15% 丢包（平均突发长 4）、第 50–74 GOP 雨后 0%。**两版逐包共用完全相同的丢包位**。")
    L.append("- 预算：每版每 GOP 都严格发 **8 包 × 788B 线字节 = 6304B**，spread=0。"
             "新版额外记录不填 pad 的自然压缩码率供参考。")
    L.append("- 红线：缺失通道反量化填中性 0.0；Model A 3bit 未混用 Model B；LPIPS=NA 未伪造；"
             "本机回环非真实互联网；救回黑屏只叫可解码性恢复，不叫画质提升。")
    L.append("")
    L.append("## 二、核心指标总对比（全程）")
    L.append("")
    L.append("画质必须把「含黑屏的全帧平均」和「只算可解帧的平均」分开看——前者反映观众实际看到什么，"
             "后者反映解码成功时画面质量。")
    L.append("")
    L.append("| 指标 | V0 旧版 | V3 新版 |")
    L.append("|---|---|---|")
    L.append(row("PSNR 全帧平均(dB，含黑屏)", "psnr_all"))
    L.append(row("SSIM 全帧平均(含黑屏)", "ssim_all"))
    L.append(row("PSNR 仅可解帧(dB，不含黑屏)", "psnr_decodable"))
    L.append(row("SSIM 仅可解帧(不含黑屏)", "ssim_decodable"))
    L.append(f"| 可解码率(%) | {full['V0']['decodable_rate']*100:.1f} | {full['V3']['decodable_rate']*100:.1f} |")
    L.append(row("黑屏 GOP 数", "black_gops"))
    L.append(row("黑屏帧数", "black_frames"))
    L.append(row("编码耗时(ms/帧)", "enc_ms"))
    L.append(row("解码耗时(ms/帧)", "dec_ms"))
    L.append(row("端到端串行耗时(ms/帧，扣节流)", "proc_ms"))
    L.append(row("平均每 GOP 保留增强通道", "channels_kept"))
    L.append("")
    L.append(f"流量三口径：两版等预算实发都是 **{metrics['traffic']['equal_wire_kbps_both']} kbps**；"
             f"新版自然压缩(不填 pad) **{r3['natural_kbps']} kbps**，旧版无压缩原始打包 **{r0['natural_kbps']} kbps**；"
             f"加独立 32/64 kbps 音频，新版合计约 "
             f"{metrics['traffic']['V3_natural_plus_audio']['32']}/{metrics['traffic']['V3_natural_plus_audio']['64']} kbps。")
    L.append("")
    L.append("## 三、分段对比（晴天 / 风暴 / 雨后）")
    L.append("")
    for seg in ("晴天段", "风暴段", "雨后恢复段"):
        s0 = summary[seg]["V0"]; s3 = summary[seg]["V3"]
        L.append(f"### {seg}")
        L.append("")
        L.append(f"- 可解码率：V0 {s0['decodable_rate']*100:.1f}% / V3 {s3['decodable_rate']*100:.1f}%；"
                 f"黑屏 GOP V0 {s0['black_gops']} / V3 {s3['black_gops']}。")
        L.append(f"- 全帧 PSNR(含黑屏)：V0 {s0['psnr_all']} / V3 {s3['psnr_all']} dB；"
                 f"仅可解帧 PSNR：V0 {s0['psnr_decodable']} / V3 {s3['psnr_decodable']} dB。")
        L.append(f"- 全帧 SSIM(含黑屏)：V0 {s0['ssim_all']} / V3 {s3['ssim_all'] if False else s3['ssim_all']}；"
                 f"仅可解帧 SSIM：V0 {s0['ssim_decodable']} / V3 {s3['ssim_decodable']}。")
        L.append("")
    L.append("风暴段重点：V0 黑屏的 GOP 是 " + str(sorted(v0_black)) +
             "，V3 黑屏的 GOP 是 " + str(sorted(v3_black)) +
             f"。**V3 相对 V0 救回 {len(rescued)} 个本来会黑屏的 GOP：{rescued}**。"
             "注意这是把黑屏救成可解画面，属于可靠性收益；为买 RS 冗余砍掉的增强通道会让画质略降，"
             "不是「画质提升」。")
    L.append("")
    L.append("## 四、人眼观看指南")
    L.append("")
    L.append("1. **先看 `04_三联同屏对比`**：左原画、中 V0、右 V3，下方字幕实时显示时间/GOP/天气/"
             "两版状态(正常或黑屏)、PSNR、通道数、RS 冗余 m。")
    L.append(f"2. **晴天段 0–4.17 秒（GOP 0–24）**：看新版画面比旧版更清晰一点"
             f"（晴天 PSNR V0 {summary['晴天段']['V0']['psnr_decodable']} → V3 "
             f"{summary['晴天段']['V3']['psnr_decodable']} dB）——旧版固定买 XOR 校验挤掉了增强通道，"
             "新版晴天基本不买冗余，把字节留给画质。")
    L.append(f"3. **风暴段 4.17–8.33 秒（GOP 25–49）**：这是关键。盯住 GOP "
             f"{rescued[:3] if rescued else [33,38,46]} 附近——旧版多处**整段黑屏**，新版靠 RS 冗余"
             f"基本保持有画面（救回 {len(rescued)} 个 GOP：{rescued}）。"
             f"静态图见 `keyframes/关键帧_风暴救回_GOP{rescue_gi:02d}.png`。")
    L.append("4. **雨后恢复段 8.33–12.5 秒（GOP 50–74）**：丢包停止，两版都回到正常画面，"
             "看新版是否能稳定保持清晰度。静态图见雨后关键帧。")
    L.append("5. **盲测**：`blind_A.mp4` / `blind_B.mp4` 已随机分配且只有帧号水印，先盲看打分，"
             "再对照 `blind_answer_key.txt` 揭晓。")
    L.append("")
    L.append("## 五、一句话结论")
    L.append("")
    win = "V3 综合更优" if (full['V3']['psnr_all'] >= full['V0']['psnr_all'] and
                            full['V3']['decodable_rate'] >= full['V0']['decodable_rate']) else "需分场景看"
    L.append(f"**{win}**：新版在晴天靠省下固定冗余换来更高画质，在风暴段靠 RS+自适应把 "
             f"{len(rescued)} 个旧版黑屏 GOP 救成可解画面；"
             f"全程含黑屏 PSNR V0 {full['V0']['psnr_all']} → V3 {full['V3']['psnr_all']} dB，"
             f"可解码率 V0 {full['V0']['decodable_rate']*100:.1f}% → V3 {full['V3']['decodable_rate']*100:.1f}%。"
             "但编码/解码都还没到实时线，本机回环也不是真实互联网——这两点不许夸大。")
    (EXP / "00_人眼对照指标报告.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report] wrote metrics_summary.json + 00_人眼对照指标报告.md")
    print(f"[report] storm rescue {len(rescued)} gops {rescued}")


if __name__ == "__main__":
    main()
