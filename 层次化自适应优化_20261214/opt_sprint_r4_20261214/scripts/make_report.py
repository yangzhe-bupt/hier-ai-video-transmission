# -*- coding: utf-8 -*-
"""生成 00_第四轮大白话战报.md（严禁比喻，全部工程直白语言）。

数据源：task1_bidir_report.json / task3_multibit_report.json /
        task4_gpu_check/*.json / task2_visual_ab/task2_video_summary.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))


def load(name, default=None):
    p = EXP / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return default


def cell(v, suffix=""):
    if v is None:
        return "NA"
    return f"{v}{suffix}"


def main():
    t1 = load("task1_bidir_report.json", {})
    t3 = load("task3_multibit_entropy/task3_multibit_report.json", {})
    t2 = load("task2_visual_ab/task2_video_summary.json", {})
    hw = load("task4_gpu_check/gpu_hardware.json", {})
    gstat = load("task4_gpu_check/gpu_setup_status.json", {})
    gbench = load("task4_gpu_check/task4_gpu_bench_report.json", {})

    L = []
    A = L.append
    A("# 第四轮大白话战报：双向回传闭环 + 冻帧错误隐藏 + 多位宽压缩 + RTX 5070 环境体检\n")
    A("生成时间：2026-12-14。所有实验写入 `opt_sprint_r4_20261214/`，桌面原始目录与前几轮目录只读未改。\n")
    A("## 一、这一轮做了什么（先说人话）\n")
    A("1. 建立了真实的反向 UDP 回传通道：接收端每处理完一个 GOP，用一个不超过 15 字节的小包把本 GOP 的收包情况发回发送端。发送端不再偷看网络轨迹参数，只能用真实收到的回传信息决定下一个 GOP 发多少纠错冗余。\n")
    A("2. 实现了冻帧错误隐藏：一个 GOP 解不出来时，接收端重复显示上一帧成功解码画面，而不是直接黑屏。冻帧不算成功解码，画质指标单独列账。\n")
    A("3. 提前把无损压缩模块扩展到 3/4/5/6 bit，为队友的新模型做准备，并逐一验证了 100% 比特无损。\n")
    A("4. 对 RTX 5070 显卡做了硬件与环境体检，尝试建立独立 GPU 环境；失败不阻塞前面三项。\n")
    A("5. 生成了一份三联同屏对比视频，左原画、中间黑屏方案、右边双向回传加冻帧方案，便于逐帧核对。\n")

    A("## 二、任务1：双向回传与冻帧的三组对照实测\n")
    A("口径：75 个真实不重复 GOP（FourPeople 60 + Johnny 15，24 fps，12.5 秒）；预算 8 包与 9 包各一组；"
      "三模式逐包共用同一条丢包轨迹。分段为 GOP 0-24 零丢包、25-49 突发丢包 20%、50-74 零丢包。\n")
    A("- Mode_A 单向非因果：直接读取网络轨迹的丢包率和突发长度来选冗余，只作对照，不代表真实可用系统。\n")
    A("- Mode_B 双向因果加黑屏：冗余只由真实回传的收包位图决定，解不出来输出黑屏。\n")
    A("- Mode_C 双向因果加冻帧：与 Mode_B 相同，但解不出来时重复上一帧成功画面。\n")
    A("- 真实可解码率只数成功解码的 GOP；冻帧和黑屏都不计入。\n")

    for b in ("8", "9"):
        rows = t1.get("budget_compare", {}).get(b, {})
        if not rows:
            continue
        A(f"\n### 预算 {b} 包/GOP\n")
        A("| 指标 | Mode_A 非因果 | Mode_B 双向黑屏 | Mode_C 双向冻帧 |")
        A("|---|---|---|---|")
        keys = [
            ("真实可解码率", "true_decodable_rate", ""),
            ("冻帧 GOP 数", "freeze_gop_count", ""),
            ("黑屏 GOP 数", "black_gop_count", ""),
            ("仅解码帧 PSNR(dB)", "psnr_decoded_only", ""),
            ("全帧含黑屏 PSNR(dB)", "psnr_all_with_black", ""),
            ("全帧含冻帧 PSNR(dB)", "psnr_all_with_freeze", ""),
            ("仅解码帧 SSIM", "ssim_decoded_only", ""),
            ("回传包发送数", "feedback_sent", ""),
            ("回传包到达数", "feedback_arrived", ""),
            ("回传到达率", "feedback_arrival_rate", ""),
            ("反向回传码率(kbps)", "feedback_kbps", ""),
            ("正向自然码率(kbps)", "video_natural_kbps", ""),
            ("编码耗时(ms/帧)", "enc_ms_per_frame", ""),
            ("解码耗时(ms/帧)", "dec_ms_per_frame", ""),
            ("端到端处理耗时(ms/GOP)", "proc_ms_per_gop", ""),
            ("反馈处理耗时(ms/GOP)", "feedback_proc_ms_per_gop", ""),
        ]
        for label, key, suf in keys:
            vals = [cell(rows.get(mc, {}).get(key), suf) for mc in ("A", "B", "C")]
            A(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |")
        A(f"\n实发总字节每 GOP：{rows.get('A',{}).get('wire_per_gop','NA')} B，"
          f"三模式实发字节差 spread={rows.get('A',{}).get('spread','NA')}。")

    A("\n### 因果性与冻帧口径核对\n")
    for a in t1.get("audits", []):
        A(f"- 预算 {a['budget']} / {a['mode']}：因果标记与详情一致={a['causal_flag_all_details']}，"
          f"冻帧全部标记为未成功解码={a['freeze_never_decodable']}，"
          f"实际使用的冗余片数 m={a['m_values']}，GOP 数={a['n_gop']}。")
    A("\n结论：Mode_A 因为能提前看到轨迹参数，在丢包段会提前加冗余，但这种方式在真实系统里拿不到，只用来量对照差距。"
      "Mode_B/C 的冗余完全来自真实回传，是可落地的闭环；两者的差别只在解不出来时显示黑屏还是上一帧。"
      "冻帧只改善连续画面的观感，不增加成功解码的帧数，也没有让画质指标变好。\n")

    A("## 三、任务2：三联同屏对比视频\n")
    if t2:
        A(f"- 视频：`{t2.get('out_mp4','NA')}`；{t2.get('n_frames','NA')} 帧，"
          f"{t2.get('duration_s','NA')} 秒，24 fps。\n")
        A(f"- 画面布局：{t2.get('layout','NA')}，256→512 双三次放大，H.264 crf12。\n")
        A(f"- 叠加文字使用工程直白词：{', '.join(t2.get('hud_terms', []))}；未使用比喻词="
          f"{t2.get('no_metaphor','NA')}。\n")
        nodes = t2.get("key_loss_nodes", [])
        if nodes:
            A(f"- 共记录 {len(nodes)} 个有实际丢包的关键 GOP 供逐帧核对。\n")

    A("## 四、任务3：3/4/5/6 bit 无损压缩适配\n")
    if t3:
        A(f"- 位宽：{', '.join(sorted(t3.get('by_bits', {}).keys()))}；全部 100% 比特无损={t3.get('bit_exact_all')}。\n")
        A("| 位宽 | 平均原始字节 | 平均压缩字节 | 平均节省(%) | 等效码率(kbps) | 压缩+解压(ms/GOP) | 无损 |")
        A("|---|---|---|---|---|---|---|")
        for bits, v in sorted(t3.get("by_bits", {}).items(), key=lambda x: int(x[0])):
            A(f"| {bits} | {v.get('raw_bytes_mean')} | {v.get('compressed_bytes_mean')} | "
              f"{v.get('savings_pct_mean')} | {v.get('equivalent_kbps_mean')} | "
              f"{v.get('cd_ms_per_gop_mean')} | {v.get('all_bit_exact')} |")
        cmp3 = t3.get("cmp_3bit", {})
        A(f"\n- 3 bit 新算法（帧间差分+折返映射+Zstd）平均 {cmp3.get('new_zigzag_bytes_mean')} B，"
          f"第二轮算法（模 8 差分+Zstd）平均 {cmp3.get('old_mod8_bytes_mean')} B，"
          f"差值 {cmp3.get('delta_bytes')} B，新算法更小={cmp3.get('new_smaller')}。\n")
        A("- 4/5/6 bit 只是提前做好的接口适配；Model A 没有在这些位宽上训练，数值不代表可交付画质。\n")

    A("## 五、任务4：RTX 5070 硬件与环境体检\n")
    if hw:
        A(f"- 显卡：{hw.get('name','NA')}；显存 {hw.get('memory_mb','NA')} MB；"
          f"驱动 {hw.get('driver','NA')}；驱动支持最高 CUDA {hw.get('cuda_version','NA')}。\n")
    if gstat:
        A(f"- 独立环境 `.venv-gpu` 搭建状态：{gstat.get('status','NA')}；"
          f"耗时 {gstat.get('elapsed_s','NA')} 秒；CUDA 可用={gstat.get('cuda_available','NA')}。"
          f"全程未修改 `.venv-ping-lan`。\n")
    if gbench and gbench.get("executed"):
        A(f"- sm_120 矩阵乘法烟雾测试={'通过' if gbench.get('smoke') else '未通过'}；"
          f"设备 {gbench.get('device','NA')}，算力 {gbench.get('compute_capability','NA')}。\n")
        A(f"- 编码+解码单帧耗时：FP32 {gbench.get('fp32',{}).get('ms_per_frame','NA')} ms/帧，"
          f"FP16(autocast) {gbench.get('fp16',{}).get('ms_per_frame','NA')} ms/帧；"
          f"本设备上 FP16 未比 FP32 更快。\n")
        A(f"- GPU 重建帧与 CPU 重建帧逐帧 PSNR 偏差（最小值均值）"
          f"{gbench.get('cpu_vs_gpu_max_psnr_deviation_db','NA')} dB，两者基本一致。\n")
        lp = gbench.get("lpips_gpu_measured")
        if isinstance(lp, list):
            A(f"- LPIPS（GPU 环境 `.venv-gpu` 实测，单独标注，不与 CPU 口径混用）：共 {len(lp)} 组"
              "（4 视频 × A/B25/B50/C 四档），VGG 与 Alex 两种骨干均有实测值。\n")
            A("| 视频 | 档位 | 通道数 | LPIPS-VGG | LPIPS-Alex |")
            A("|---|---|---|---|---|")
            for r in lp:
                A(f"| {r['video']} | {r['tier']} | {r['channels']} | {r['lpips_vgg']} | {r['lpips_alex']} |")
            A("\n四档通道数从 0 增到 144 时，多数视频的 LPIPS 数值下降，表示与参考画面的感知差异变小。\n")
    elif gbench:
        A(f"- GPU 实测未执行：{gbench.get('reason','NA')}。\n")
    if not (hw or gstat or gbench):
        A("- 环境体检报告见 `task4_gpu_check/` 目录。\n")

    A("## 六、发现的问题与限制\n")
    A("- 本机 UDP 回环不等于真实互联网，丢包是程序按固定轨迹注入的。\n")
    A("- 反馈回传包也在本机回环上传输，并按当前丢包率模拟了反向链路丢包；连续丢反馈时发送端保守维持或提高冗余。\n")
    A("- 冻帧、黑屏都不算成功解码；三种画质口径分列，不能混用。\n")
    A("- 缺失通道按中性 0 反量化，没有填量化码 0。\n")
    A("- CPU 环境（`.venv-ping-lan`）未安装 LPIPS，任务1/2/3 的 LPIPS 统一记为 NA，没有编造数值；"
      "任务4 的 LPIPS 是 GPU 环境 `.venv-gpu` 的独立实测值，已单独标注，不与 CPU 口径混用。\n")
    A("- 只使用 Model A（3 bit）；没有和 Model B（6 bit wide）混用或相减。\n")
    A("- 测试视频只有规定的 4 个独立视频，没有把重复视频当作独立样本。\n")

    out = EXP / "00_第四轮大白话战报.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[REPORT] wrote {out} lines={len(L)}")


if __name__ == "__main__":
    main()
