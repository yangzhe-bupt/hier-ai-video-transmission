# Overnight 迭代日志（2026-12-10）

## 02:50 Phase 0 基线冻结与护栏 — DONE (PASS)
- 创建 overnight_iter_20261210/{scripts,reports,logs,handover,data/cache}。
- 环境故障 BLK-01：桌面原始目录被沙箱动态隔离；改用工作区只读归档副本（哈希一致），固化 runpy.sh。
- scripts/common.py：统一只读资源、编解码、指标、字节口径（METH-02 中性0）。
- scripts/guard_tests.py 全绿：权重SHA b77d15ca；4视频哈希互异；A=19.2089/B25=19.7194/B50=20.3991/C=21.28dB；字节严格单调；能量降序SSIM 0违例；错误填充-1得16.82dB；确定性推理通过。
- 落盘 reports/guard_tests_report.json, reports/metrics_ledger.jsonl, logs/blockers.md。
- 结论：护栏建立完成，允许进入 Phase 1。

## 03:25 Phase 1 层次化表示优化 — DONE (KEEP after patch)
- 5 准则对比（含排序头真实字节）：per_gop_energy 与 static_ablation_gain 在 4/4 视频 0 违例；
  index 在 FourPeople SSIM 4 违例（索引伪影）；static_global_energy/hybrid_g8 在 FourPeople 违例（静态泛化失败）。
- 最优准则 static_ablation_gain（BD 面积最高），但在训练视频 reference 有4个SSIM违例。
- 主脚本 tier 决策只锁 best_order 导致 REVERT（判据缺陷）；补丁 phase1_tier_decide.py 对多候选准则评估：
  **KEEP per_gop_energy + tiers4 [0,36,72,144] + bits3**（4/4 全单调，留出 0 违例）。
- bits=4 未训练仅作 RD 上界参考，禁止称可交付。LPIPS=NA，补 MS-SSIM/GMSD 自实现。
- 产物：phase1_criteria_report.json / phase1_rd_scan.json / best_layering_config.json / phase1_static_orders.json。

## 03:10 Phase 3 解码剖析 — DONE
- 逐模块耗时 + num_threads(1/2/4/8) + JIT freeze + channels_last + dynamic int8。
- 最优 54.11ms/帧 vs 41.67ms 实时线（约1.3x）；实现效率问题，非路线内在矛盾。
- 产物：phase3_decode_profile.json。

## 03:25 Phase 2/UDP 修正重跑中
- Phase 2 首版 FEC 判定错误（BL+FEC 与 Fixed 可解码率全同，eq_spread=0.185），已重写为
  统一等预算 + common 2块 + XOR parity 单块恢复；重跑中。
- UDP 首版账单分母误用墙钟 elapsed，已改按 send_span 计算码率 + 每 GOP 发送起算 deadline；重跑中。

## 03:44 Phase 2 四臂对照 — DONE (修正后有效)
- 首版 FEC 判定错误（BL+FEC 与 Fixed 全同）+ eq_spread=0.185；重写为统一等预算 + common 2块 XOR parity 单块恢复。
- 最终结果：48 场景 eq_spread=0.000（严格等实发字节）；8 场景 FEC 可解码性正收益 +0.333（单块丢包 pi5_b4/pi10_b2），0 负收益；recovered_gops 计数一致。
- 收益严格限定为"可解码性恢复"，非画质提升。产物 phase2_four_arm.json / phase2_gains.json / phase2_events.jsonl。

## 03:44 Phase 3 UDP 端到端 — DONE
- 修正账单分母（send_span 而非墙钟 elapsed）与每 GOP 发送起算 deadline。
- 视频系统码率：名义 327.31 kbps，本地回环实测 137-155 kbps（含 sleep/调度开销）；<1Mbps 成立但仅本地回环视频码流。
- on_time=0/12：解码 485ms/GOP > 167ms deadline，真实实现效率结论；缓冲扫描 0-128ms 均 0（非离散 FIFO 悬崖，是解码本身超时）。
- 音频 32/64kbps 独立列账未混入。产物 phase3_udp_bills.json / phase3_deadline_trace.jsonl / phase3_buffer_scan.json。

## 03:44 Phase 4 终版复验与交接 — DONE
- 红线审计 PASS（0 违例，19 文件；修复审计报告自指误报）。
- 交接文件全生成：00 战报 / 01 证据索引delta(7列) / 02 对比总表 / 03 UDP与解码报告 / 04 红线自检 / manifest_sha256.csv(49项)。
- Q1 深化/KEEP per_gop_energy+tiers4+bits3；Q2 等字节四臂落地；Q3 码率账实测+解码剖析。1Mbps/实时/720p 均未达成。
