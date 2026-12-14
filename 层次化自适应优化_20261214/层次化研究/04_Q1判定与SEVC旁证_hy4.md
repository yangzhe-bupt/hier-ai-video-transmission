# Q1 判定更新与 SEVC 旁证审计（hy4 推理型）

> 时间：2026-12-09　任务：判断新发现的 SEVC BL/EL 证据把表示层 Q1 推进到哪一步
> 结论先行：**Common32 三档 Q1 = 未证；SEVC 证据仅为方法学模板/类比旁证，不构成 Q1 成立依据。**

## 一、新证据（事实，已核验哈希）

- `gop24frame_layered_probe/` 24 帧 FourPeople 720P@24fps 真实 SEVC 码流。
- `switch_proof.json`（SHA256 `0d6428f6…de94a1`）：GOP0 帧 1-12 用 BL-only，GOP1 帧 13-24 切 BL+EL；切换后 12 帧 `switch_vs_standalone_state_error` 全为 **0.0**，即与"从帧 13 I 帧独立全解码"逐帧状态一致。
- `lpips.json`（SHA256 `98bc6926…67313dd2`）：full 均值 0.1127 严格优于 BL 0.3142；增益全在 P 帧（BL 0.3314 vs full 0.1115），I 帧两者相等 0.1247；码率 338912 → 674512 bps。
- limitations 明确：手动完整字节重建、无丢包；仅在 I 重置处切换、官方 fast_flag 整流固定；画质/时延需另评。

## 二、Q1 推进程度

- **(a) 已证（仅限本 SEVC 码流）**：BL-only 独立可解码；I 边界切换状态零误差；full 画质严格优于 BL，增益来自 P 帧。
- **(b) 仅 SEVC 特例、不可外推**：依赖规范化 GOP/I-reset、fast_flag 固定、完整字节、无丢包。Common32 的 `public=mean(Z,T)`、`individual=Z-public` 再 2× 降采样，没有等价的独立解码语义；数值不可外推，且 C 未必等于原始 Z。
- **(c) 缺口**：三档实验为零、缺中间档、独立解码未测、非丢包/非实时/非 1 Mbps。
- **判定：Q1 = 未证（SEVC 类比 = 部分证，仅作模板）。**

## 三、反伪证清单

| 误读 | 证伪检查 |
|---|---|
| err=0 ⇒ 可任意切换 | 逐帧比 A-only 与 full 状态，非 I 边界必漂移 |
| 两档差 ⇒ 三档单调已证 | 补中间档，逐帧（非均值）验 A≥B≥C |
| I 帧相等 ⇒ 特征无用 | 分帧型统计，价值在 P 帧 |
| 离线拼接 ⇒ 1 Mbps 实时可流切 | 目标码率 + 丢包重跑，测切换缓冲/时延 |

哈希仅证完整性，不证可外推。

## 四、Common32 三档试验协议（交杨哲/毕然执行）

固定同帧/权重/GOP/量化、确定性解码，仅变特征；解码器恒收 full-size latent：

- **A（common-only）**：`Ẑ = broadcast(public)`，individual 置零。
- **B（common+部分 individual）**：`Ẑ = public + up2x(ρ·individual)`，ρ∈{0.25, 0.5}。
- **C（full）**：`Ẑ = public + individual`。
- **C′（上界）**：原始未分解 Z。

逐帧记录：LPIPS（alex 0.1.4）、PSNR；**字节** = common + individual + 总计与码率；state_error（A/B vs C）；独立解码误差（A 从零 vs 序列内）；时延。

**判定阈值**：A 在 GOP 边界 state_error 与输出误差 = 0（≤1e-6）且优于灰度基线；每 seed 每 P 帧 A≥B≥C、违例≤1%、均值间隔>0.01；A≈B 或 B≈C 报"中间档无效"；字节 A<B<C 严格。≥5 seed，报均值±std 与逐 seed 单调；锁 fast_flag 等价整流、禁采样。

## 五、责任切分与最小充分证据集

- **本地可做（已完成/进行中）**：哈希与字段审计、事实表、协议与预注册证伪、结果模板、numpy 三档机制自检、SEVC 规范核对。
- **队友（需 torch，必须）**：A/B/C/C′ 逐帧 LPIPS + 字节 + state_error、多 seed、2× 降采样重建确认。
- **充分集**：① ≥5 seed 逐帧 LPIPS；② 逐帧字节；③ A 边界 err=0；④ B 严格居中。①②③ 过 → 离线证；B 塌 → 部分证；A 失败 → 推翻；丢包/1 Mbps 后补。

## 六、给蒋立果的本周动作

**冻结"Q1 已证"的说法，把 SEVC 证据降为旁证**；立即让杨哲/毕然产出首组 common-only 独立解码与中间档单调的逐帧 LPIPS + 字节，作为继续/推翻的唯一依据。
