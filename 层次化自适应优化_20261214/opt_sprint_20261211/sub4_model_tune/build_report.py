"""汇总 sub4_model_tune 四项实验为 report.json（只写本目录）。"""
from __future__ import annotations
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent


def jload(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def tiers(section, v):
    return {k: section[v][k] for k in ("A", "B25", "B50", "C")}


def delta(before, after, key):
    return round(after[key] - before[key], 4)


s1, s2, s3 = jload("tune1_summary.json"), jload("tune2_summary.json"), jload("tune3_summary.json")
s4, s4d = jload("tune4_summary.json"), jload("tune4_summary_dec.json")
speed = jload("timing_summary.json")

r1 = {}
for v in ("Johnny", "FourPeople"):
    b, a = tiers(s1["baseline"], v), tiers(s1["final"], v)
    r1[v] = dict(
        before={k: [b[k]["psnr"], b[k]["ssim"]] for k in b},
        after={k: [a[k]["psnr"], a[k]["ssim"]] for k in a},
        delta_psnr={k: delta(b[k], a[k], "psnr") for k in b},
        delta_ssim={k: round(a[k]["ssim"] - b[k]["ssim"], 5) for k in b},
        frame_monotonic_before=s1["baseline"][v]["frame_monotonic"],
        frame_monotonic_after=s1["final"][v]["frame_monotonic"],
    )

r2 = {}
for v in ("Johnny", "FourPeople"):
    b, a = s2["baseline"][v], s2["final"][v]
    cb, ca = tiers(s2["baseline_clean"], v), tiers(s2["final_clean"], v)
    r2[v] = dict(
        burst_mask_before=dict(psnr_K144=b["mean_psnr_K144"], ssim_K144=b["mean_ssim_K144"],
                               psnr_K0=b["mean_psnr_K0"], ssim_K0=b["mean_ssim_K0"]),
        burst_mask_after=dict(psnr_K144=a["mean_psnr_K144"], ssim_K144=a["mean_ssim_K144"],
                              psnr_K0=a["mean_psnr_K0"], ssim_K0=a["mean_ssim_K0"]),
        clean_before={k: [cb[k]["psnr"], cb[k]["ssim"]] for k in cb},
        clean_after={k: [ca[k]["psnr"], ca[k]["ssim"]] for k in ca},
    )

r3 = {}
for v in ("Johnny", "FourPeople"):
    b, a = tiers(s3["eval_before"], v), tiers(s3["eval_after"], v)
    r3[v] = dict(
        before={k: [b[k]["psnr"], b[k]["ssim"]] for k in b},
        after={k: [a[k]["psnr"], a[k]["ssim"]] for k in a},
        delta_psnr={k: delta(b[k], a[k], "psnr") for k in b},
        teacher_reference_psnr=dict(A=19.1404 if v == "Johnny" else 20.5743,
                                    C=24.4991 if v == "Johnny" else 24.4768),
    )

r4 = dict(
    modelB_unslim_holdout=s4["baseline_unslim"],
    modelB_slim_4bit_untrained_holdout=s4["baseline_slim_untrained"],
    modelB_slim_4bit_bottleneck_only_final=s4["final"],
    modelB_slim_4bit_plus_decoder_final=s4d["final"],
    nominal={"original_bytes_per_gop": s4["nominal_bytes_per_gop_original"],
             "slim_bytes_per_gop": s4["nominal_bytes_per_gop_slim"],
             "original_mbps_24fps": s4["nominal_mbps_original_24fps"],
             "slim_mbps_24fps": s4["nominal_mbps_slim_24fps"],
             "project_recorded_baseline_mbps": 10.111,
             "project_recorded_baseline_psnr_db": 35.3,
             "note": "名义码率按特征元素×bit 透明计算，与项目 10.111Mbps/35.3dB 口径不同；不混用"},
    checkpoint_recorded_psnr_db=32.4952,
)

report = {
    "agent": "sub4-model",
    "task": "动模型本身：微调 / 轻量蒸馏 / Model B 瓶颈压缩",
    "created_at": "2026-12-11",
    "runtime": {
        "device": "CPU", "torch": "2.15.0+cpu", "cpu_cores": 24, "threads_used": 8,
        "python_exe": "E:/PING_6G_AI_Codec_20261209/_桌面主副本_PING班课程/.venv-ping-lan/Scripts/python.exe",
        "cuda_available": False,
        "note": "按 env_check.json runtime 判定为 CPU 轻量快速验证模式；每项先 1 GOP 烟雾测试再全量，单项均 <30 分钟",
    },
    "evidence_rules": {
        "writes_only_to": "E:/PING_6G_AI_Codec_20261209/opt_sprint_20261211/sub4_model_tune/",
        "desktop_original_readonly": True,
        "videos": "reference/sample 训练，Johnny/FourPeople 严格留出；check.mp4 禁用",
        "missing_channel_fill": "中性 0.0（绝不填量化码 0=-1.0）",
        "model_determinism": "确定性推理；随机性仅用于训练采样与丢包轨迹，无多推理 seed",
        "lpips": "NA（环境缺失，未伪造）",
        "model_separation": "Model A 3bit MoE 与 Model B Common32 wide 6bit 权重/口径严格分离",
        "black_screen_claim": "丢分片实验基线未出现纯黑屏；仅记录可解码性退化，不称画质提升",
        "bits4_note": "4bit/未训练路径仅作上界或探索，不作可交付画质",
    },
    "directions": [
        {
            "id": 1, "name": "Nested Dropout 有序失活 + L1/0.5*(1-SSIM) 微调 Model A 解码尾部",
            "device": "CPU", "steps": len(s1["steps"]), "elapsed_s": s1["elapsed_s"],
            "trained": "冻结编码器/上采样/decode_stage5；微调 temporal_decoder.decode_stage4 + spatial_decoder（999,324 参数）",
            "k_list": s1["k_list"], "loss": s1["loss"],
            "holdout": r1,
            "timing_ms_per_frame": {"before_K0": speed["modelA_base_K0_ms"], "after_K0": speed["tune1_K0_ms"],
                                    "before_K144": speed["modelA_base_K144_ms"], "after_K144": speed["tune1_K144_ms"]},
            "verdict": "负结果为主：A 档 Johnny +0.12dB、FourPeople -0.07dB；C 档 -0.18/-0.40dB；FourPeople SSIM 出现 4/24 逐帧违例，未达到 4/4 视频零违例。",
            "weights": "tune1_nested_dropout.pt", "summary": "tune1_summary.json",
        },
        {
            "id": 2, "name": "包级丢包 Mask（common 4 分片丢 1–2 片）联合微调",
            "device": "CPU", "steps": len(s2["steps"]), "elapsed_s": s2["elapsed_s"],
            "trained": "同方向1 解码尾部；训练 K∈{0,36,144} 与 1–2 片 common 置零，individual 保留或截断，无 FEC/重传",
            "holdout": r2,
            "timing_ms_per_frame": {"before_K0": speed["modelA_base_K0_ms"], "after_K0": speed["tune2_K0_ms"],
                                    "before_K144": speed["modelA_base_K144_ms"], "after_K144": speed["tune2_K144_ms"]},
            "black_screen_check": "K144 丢 1–2 片基线已有 20.6–24.1dB 可辨识画面；K0+丢片 15.9–19.9dB；未观察到纯黑屏，故不得写'画质提升'",
            "verdict": "负结果：Johnny K144 22.15→22.22dB 微增，FourPeople 23.45→21.74dB 退化；干净 A 档 19.14→17.87/20.57→19.40dB，明显回归。",
            "weights": "tune2_packet_mask.pt", "summary": "tune2_summary.json",
        },
        {
            "id": 3, "name": "轻量 spatial_decoder 蒸馏测速",
            "device": "CPU", "steps": len(s3["steps"]), "elapsed_s": s3["elapsed_s"],
            "trained": "3×3/Swin 块→Depthwise Separable 残差卷积，PatchExpansion→1×1 Conv+PixelShuffle，通道 72→36→24→12；10,116 参数（教师 216,882）",
            "loss": "L1+0.5*(1-SSIM)+0.5*MSE(学生图,教师图)+0.25*逐层特征MSE",
            "holdout": r3,
            "speed_within_script": s3["speed_after"],
            "speed_unified_measure_ms_per_frame": {"student_full_K0": speed["tune3_student_full_K0_ms"],
                                                    "student_full_K144": speed["tune3_student_full_K144_ms"]},
            "verdict": "速度正收益、画质仅部分保住：学生 spatial_decoder 3.32ms/帧（教师 69.75ms），完整解码 20.53ms/帧 <41.67ms 实时线；但 A 档 Johnny 19.14→16.74dB、FourPeople 20.57→17.72dB，C 档 24.50/24.48→18.63/20.55dB，未达无损替代。",
            "weights": "tune3_lite_spatial_decoder.pt", "summary": "tune3_summary.json",
        },
        {
            "id": 4, "name": "Model B Common32 wide 6bit 瓶颈瘦身（1×1 降维+4bit STE+还原）",
            "device": "CPU", "steps": len(s4["steps"]), "elapsed_s": round(s4["elapsed_s"] + s4d["elapsed_s"], 1),
            "trained": "冻结编码器；64→10 通道 1×1 Conv3d + 空间 stride2 + 4bit STE + ConvTranspose 还原；另试联合解码器微调（40 step）但更差",
            "bottleneck_shapes": {"modelB_common": "(1,1,64,32,32)", "modelB_individual": "(1,3,64,32,32)",
                                  "slim": "(1,10,4,16,16)"},
            "holdout": r4,
            "timing_ms_per_frame": {"modelB_unslim": speed["modelB_unslim_ms"],
                                    "slim_bottleneck_only": speed["tune4_bn_only_ms"],
                                    "slim_with_decoder_tuning": speed["tune4_bn_decoder_ms"]},
            "verdict": "强负结果：未瘦身 40.04/41.07dB，未训练 4bit 瓶颈 13.52/12.97dB，25 step 仅回至 13.65/13.13dB；联合解码器 40 step 崩到 12.02/9.76dB。约 0.98Mbps 档位未守住画质，不可交付。",
            "weights": ["tune4_bottleneck_4bit.pt", "tune4_bottleneck_4bit_dec.pt", "tune4_modelb_dec_dec.pt"],
            "summary": ["tune4_summary.json", "tune4_summary_dec.json"],
        },
    ],
    "overall": {
        "positive": [
            "方向3 轻量学生解码器速度达标：spatial_decoder 3.32ms/帧、完整解码 20.53ms/帧，CPU 上低于 41.67ms 实时线；画质保留约 70–84% PSNR，可作为后续继续训练的候选。",
            "方向2 在 Johnny 的 1–2 片突发丢包 K144 上有 +0.07dB 微弱收益，但不稳健。",
        ],
        "negative": [
            "方向1 Nested Dropout 微调未实现 4/4 视频零违例，FourPeople 出现 4 个 SSIM 逐帧违例，C 档下降。",
            "方向2 干净档明显回归，不能并入主线。",
            "方向4 0.98Mbps 4bit 瓶颈严重掉画质，联合解码器微调失败；Model B 基线 35.3dB/10.111Mbps 不可在该压缩档守住。",
        ],
        "not_fully_run_due_to_cpu": [
            "所有模型训练均冻结主干、小步数快速验证；未做大规模 epoch 级训练。",
            "方向3 学生虽达实时线，但 200 step 后仍低于教师画质，未继续加长训练。",
            "方向4 未尝试更宽学生/更低码率网格搜索与更多训练数据。",
        ],
        "timing_caveat": "单帧耗时在 Johnny 第 0 GOP、8 threads 下测量；同机其他 Agent 并发跑基准，数值有波动，仅作相对参考。",
    },
    "files": {
        "scripts": ["probe_env.py", "tune_common.py", "tune1_nested_dropout.py", "tune2_packet_mask.py",
                    "tune3_lite_decoder.py", "tune4_modelb_bottleneck.py", "measure_timing.py", "build_report.py"],
        "weights": ["tune1_nested_dropout.pt", "tune2_packet_mask.pt", "tune3_lite_spatial_decoder.pt",
                    "tune4_bottleneck_4bit.pt", "tune4_bottleneck_4bit_dec.pt", "tune4_modelb_dec_dec.pt"],
        "logs": ["tune1_full_rerun.log", "tune2_full.log", "tune3_full_rerun.log", "tune4_full.log",
                 "tune4_full_dec.log", "measure_timing.log", "tune1_metrics.jsonl", "tune2_metrics.jsonl",
                 "tune3_metrics.jsonl", "tune4_metrics.jsonl"],
        "reports": ["report.json", "timing_summary.json",
                    "tune1_summary.json", "tune2_summary.json", "tune3_summary.json",
                    "tune4_summary.json", "tune4_summary_dec.json"],
    },
}
(HERE / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("wrote", HERE / "report.json")
