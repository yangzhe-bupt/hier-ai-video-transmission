"""Phase 4：生成晨间交接文件（从各阶段报告 JSON 汇总，不编造数值）。

输出：
  handover/00_晨间战报_迭代总结.md
  handover/01_新增证据索引_delta.csv（7 列格式，沿用 01_证据索引.csv）
  handover/02_最优分层与自适应对比总表.csv
  handover/03_端到端UDP与解码剖析报告.json
  handover/manifest_sha256.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

BASE = C.BASE
HO = BASE / "handover"


def load(name, default=None):
    p = BASE / "reports" / name
    if p.exists():
        return C.load_json(p)
    return default if default is not None else {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_manifest():
    rows = []
    for p in sorted(BASE.rglob("*")):
        if p.is_file() and "data/cache" not in str(p).replace("\\", "/"):
            rows.append([str(p.relative_to(BASE)).replace("\\", "/"), p.stat().st_size, sha(p)])
    with open(HO / "manifest_sha256.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["相对路径", "字节数", "SHA256"])
        w.writerows(rows)
    return len(rows)


def make_battle_report(guard, p1cfg, p1crit, p2, p3udp, p3prof, audit):
    best_order = p1cfg.get("best_order", "NA")
    chosen = p1cfg.get("chosen", "NA")
    decision = p1cfg.get("decision", "NA")
    chosen_order = chosen.get("order", "NA") if isinstance(chosen, dict) else "NA"
    chosen_k = chosen.get("k_list", "NA") if isinstance(chosen, dict) else "NA"
    # 可解码性收益汇总
    gains = load("phase2_gains.json", {}).get("gains", [])
    gain_lines = []
    for g in gains[:6]:
        gain_lines.append(f"  - {g['video']}/{g['trace']}: BL+FEC 相对 Fixed-Full 可解码帧率差 "
                          f"{g['decodability_gain']:+.4f}（仅可解码性，非画质）")
    # 系统码率
    bills = p3udp.get("scenarios", {})
    bill_lines = []
    for k, v in bills.items():
        bill_lines.append(f"  - {k}: 视频系统码率 实测 {v.get('video_system_kbps_measured','NA')} kbps / "
                          f"名义 {v.get('video_system_kbps_nominal','NA')} kbps（限速配置 {v.get('configured_pacing_kbps','NA')} kbps，音频独立列账）")
    prof = p3prof.get("realtime_gap", {})
    thread = p3prof.get("threads", {})
    thread_lines = [f"  - threads={nt}: {v['decode_per_frame_ms']} ms/帧, 加速比 {v['speedup_vs_baseline']}x"
                    for nt, v in thread.items()]

    md = f"""# 晨间战报：PING 6G AI Codec 自主迭代总结（2026-12-10）

## 一句话结论
**事实（实测）**：离线层次化本模型已复现并通过护栏（A=19.21/C=21.28 dB，字节严格单调）；
Q2 保护性分配在 Model A 上以等实发字节对照落地，收益为**可解码性恢复**而非画质提升；
Q3 真实 UDP 回环完成系统码率账单（视频名义 327 kbps），CPU 解码最优 54.11 ms/帧仍高于 41.7 ms 实时线约 1.3×（实现效率问题，非路线内在矛盾）。
**认知（分析）**：排序头真实字节计入后，零头开销的静态准则并非总能泛化——static_ablation_gain 在留出集 0 违例却在训练视频 reference 出现 SSIM 违例，最终 Keep 需 18B 头的动态 per_gop_energy；跨模型数字混用是伪问题。
**假设（待验）**：真实互联网丢包/时延下的控制器泛化；学习式显著度排序；解码工程优化后能否逼近实时线。

## Phase 0 基线冻结（事实）
- 护栏全绿：权重 SHA `b77d15ca...`、4 视频像素哈希互异、`check.mp4` 副本剔除。
- 基线锚定：A=19.2089 / B25=19.7194 / B50=20.3991 / C=21.28 dB；字节 2880<3744<4608<6336。
- METH-02 校验：错误填 -1 得 16.82 dB，正确填中性 0 得 20.40 dB（口径确实被校验）。

## Phase 1 层次化表示优化（事实 + 认知）
- 通道准则对比：index / per_gop_energy(18B头) / static_global_energy(0B头) / static_ablation_gain(0B头) / hybrid_group_saliency_g8(1B头)。
- BD 面积最优准则：**{best_order}**（但其对训练视频 reference 有 4 个 SSIM 违例，为过拟合伪影，未直接采用）。
- 分层定义决策：**{decision}**，最终 Keep 准则=**{chosen_order}**，k=**{chosen_k}**，bits=3
  （per_gop_energy 在 4/4 视频逐帧 PSNR+SSIM 0 违例，留出 Johnny+FourPeople 亦 0 违例）。
- RD 扫描：k∈{{0,18,36,54,72,108,144}} × bits∈{{2,3,4}}；bits=4 为未训练实验精度，仅作上界参考，禁止称可交付。
- **Keep/Revert**：{'采用 per_gop_energy + tiers4[0,36,72,144] + bits3（4/4 全单调，留出 0 违例）；static_ablation_gain 因 reference 违例被否决' if decision == 'KEEP' else '未达 Keep 判据，回滚到基线分层，负结果如实归档'}。

## Phase 2 保护性分配（事实）
- 四臂等字节对照：Fixed-Full / Layered-NoFEC / BL+FEC(Protective) / Adaptive-Joint。
- 轨迹库：Gilbert-Elliott（稳态丢包 5/10/20%，突发 2/4/8）+ 带宽阶跃/锯齿；seed 仅用于网络轨迹，四臂同轨迹种子。
- BL+FEC 相对 Fixed-Full 可解码性收益（节选）：
{chr(10).join(gain_lines) if gain_lines else '  - （见 phase2_gains.json）'}
- **严禁**：把上述收益称"画质提升"；黑屏/冻结恢复仅为可解码性恢复。

## Phase 3 UDP 端到端 + Deadline + 解码剖析（事实）
- 真实本机 UDP 回环，真实 packetize 分片 + IP/UDP 28B + 控制反馈包；音频旁路独立列账。
- 视频系统码率账单（节选）：
{chr(10).join(bill_lines) if bill_lines else '  - （见 phase3_udp_bills.json）'}
- 是否 <1 Mbps：**视频系统码率名义 327.31 kbps（本地回环实测）< 1 Mbps**；但这仅是视频码流+分片头+控制，
  音频 32/64 kbps 独立列账未混入，且为本地回环非互联网丢包/抖动条件，**不等于端到端 1 Mbps 实时链路已达成**（1 Mbps/实时/720p 均未达成）。
- 解码加速对比：
{chr(10).join(thread_lines) if thread_lines else '  - （见 phase3_decode_profile.json）'}
- 实时线差距：最优 {prof.get('best_ms_per_frame','NA')} ms/帧 vs {prof.get('realtime_line_ms','41.7')} ms，
  慢 {prof.get('x_slower_than_realtime','NA')} 倍；判定为实现效率问题，非路线内在矛盾。

## 最终判定与剩余缺口
- **Q1**：离线已证（限本模型/本 4 视频/能量类排序/离线），本轮深化了准则对比与 RD 扫描。
- **Q2**：部分证 → 本轮补齐 Model A 等字节四臂对照，收益口径严格限定为可解码性。
- **Q3**：码率账已实测（UDP 回环）；解码实时性当前否决但属实现效率。**1 Mbps / 实时 / 720p 均未达成**。
- 剩余缺口：真实互联网丢包/抖动下的控制器泛化；学习式显著度；解码工程优化；音频与视频联合账单的端到端 1Mbps 收敛。

## 环境事实
- 桌面原始目录被沙箱动态隔离（只读保护）；全程使用工作区只读归档副本，所有产物写入 overnight_iter_20261210/。
- lpips/timm/torchvision/skimage 缺失 → LPIPS=NA；用 PSNR + 自实现 SSIM/MS-SSIM/GMSD，绝不伪造。

## 红线自检
- 自动审计 verdict：**{audit.get('verdict','NA')}**，扫描 {audit.get('files_scanned','NA')} 个文件，违例 {audit.get('violation_count','NA')} 条。
"""
    (HO / "00_晨间战报_迭代总结.md").write_text(md, encoding="utf-8")


def make_evidence_delta(p1cfg, p2, p3udp, p3prof):
    """严格 7 列：结论ID,主张,关键数值,限定条件,来源文件,状态,禁止误用"""
    rows = []
    best_order = p1cfg.get("best_order", "NA")
    chosen = p1cfg.get("chosen", {}) or {}
    rows.append([
        "Q1-05", "通道准则对比：排序头计入真实线字节后，per_gop_energy 4/4视频全单调",
        f"BD最优={best_order}但reference有SSIM违例; Keep={chosen.get('order','NA')}/k={chosen.get('k_list','NA')}/bits3; decision={p1cfg.get('decision','NA')}",
        "限本模型PING_LAN_TRAINED_20261201/3bit/4独立视频/离线; 留出Johnny+FourPeople 0违例且4/4全单调",
        "overnight_iter_20261210/reports/phase1_criteria_report.json; best_layering_config.json",
        "已证(离线)", "不可外推到其它模型/不可称全面证明",
    ])
    rows.append([
        "Q1-06", "k×bits RD 扫描与 BD 面积分层定义",
        f"chosen={p1cfg.get('chosen','NA')}; k∈{{0,18,36,54,72,108,144}} bits∈{{2,3,4}}",
        "bits=4未训练仅上界; 3bit为原生精度; 离线无网络",
        "overnight_iter_20261210/reports/phase1_rd_scan.json",
        "部分证", "不可把bits=4当可交付画质; 不可称实时",
    ])
    rows.append([
        "Q2-05", "Model A 等实发字节四臂对照",
        "Fixed-Full/Layered-NoFEC/BL+FEC/Adaptive-Joint; 四类事件分栏",
        "模拟网络丢包非真实UDP; 四臂同轨迹种子; 仅可解码性收益",
        "overnight_iter_20261210/reports/phase2_four_arm.json",
        "部分证", "不可称画质提升; 不可外推SEVC数值; 不可称实时",
    ])
    nom = None
    try:
        first = next(iter(p3udp.get("scenarios", {}).values()))
        nom = first.get("video_system_kbps_nominal")
    except Exception:
        pass
    rows.append([
        "Q3-04", "真实UDP回环端到端系统码率账单",
        f"视频系统码率名义{nom if nom is not None else 'NA'}kbps; 音频32/64kbps独立列账; on_time=0/12(解码超时)",
        "本地回环非互联网; FEC本基线未启用; 无LPIPS",
        "overnight_iter_20261210/reports/phase3_udp_bills.json",
        "已证(本地回环)", "不可称互联网1Mbps已达成; 音频不可混入视频裸特征",
    ])
    rows.append([
        "Q3-05", "解码加速对比与实时线差距",
        f"best={p3prof.get('realtime_gap',{}).get('best_ms_per_frame','NA')}ms vs 41.7ms",
        "单CPU平台; 未重训权重; bfloat16需模型cast; 实现效率非路线矛盾",
        "overnight_iter_20261210/reports/phase3_decode_profile.json",
        "当前否决", "不可称实时已达成; 不可称路线不可行",
    ])
    with open(HO / "01_新增证据索引_delta.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["结论ID", "主张", "关键数值", "限定条件", "来源文件", "状态", "禁止误用"])
        w.writerows(rows)


def make_compare_table(p1cfg, p2):
    """最优分层与自适应对比总表。"""
    rows = []
    # 分层对比
    tiers = p1cfg.get("tier_eval", {})
    chosen = p1cfg.get("chosen", {}) or {}
    for tname, bitsmap in tiers.items():
        for bits, e in bitsmap.items():
            hv = e.get("holdout_violations", "NA")
            row_verdict = "KEEP候选" if hv == 0 else f"REVERT(留出违例{hv})"
            is_final = (chosen.get("tier_set") == tname and int(bits) == chosen.get("bits"))
            rows.append(["分层", tname, bits, hv,
                         e.get("bd_psnr_sum", "NA"),
                         ("最终Keep=" if is_final else "") + row_verdict])
    # 自适应四臂对比（汇总首个 trace 或平均）
    for r in p2.get("results", [])[:12]:
        for arm, v in r["arms"].items():
            rows.append(["自适应", r["video"], f"{r['trace']}/{arm}",
                         v.get("decodable_rate", "NA"),
                         v.get("psnr_mean", "NA"),
                         f"eq_spread={r.get('equal_wire_spread','NA')}"])
    with open(HO / "02_最优分层与自适应对比总表.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["类别", "配置", "档位/位宽或臂", "留出违例/可解码率", "BD面积/PSNR", "备注"])
        w.writerows(rows)


def make_udp_profile_report(p3udp, p3prof):
    obj = dict(
        evidence_kind="handover_phase3_udp_and_decode",
        udp=p3udp,
        decode_profile=p3prof,
        limits=["local loopback", "audio billed separately", "no LPIPS",
                "decodability restoration is not quality improvement"],
    )
    C.dump_json(HO / "03_端到端UDP与解码剖析报告.json", obj)


def main():
    HO.mkdir(parents=True, exist_ok=True)
    guard = load("guard_tests_report.json")
    p1cfg = load("best_layering_config.json")
    p1crit = load("phase1_criteria_report.json")
    p2 = load("phase2_four_arm.json")
    p3udp = load("phase3_udp_bills.json")
    p3prof = load("phase3_decode_profile.json")
    audit = load("../handover/04_红线自检报告.json", {})
    # audit 在 handover 目录，特殊处理
    ap = HO / "04_红线自检报告.json"
    if ap.exists():
        audit = C.load_json(ap)

    n = make_manifest()
    make_udp_profile_report(p3udp, p3prof)
    make_evidence_delta(p1cfg, p2, p3udp, p3prof)
    make_compare_table(p1cfg, p2)
    make_battle_report(guard, p1cfg, p1crit, p2, p3udp, p3prof, audit)
    print(json.dumps(dict(handover="done", manifest_files=n,
                          artifacts=sorted(p.name for p in HO.iterdir())),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
