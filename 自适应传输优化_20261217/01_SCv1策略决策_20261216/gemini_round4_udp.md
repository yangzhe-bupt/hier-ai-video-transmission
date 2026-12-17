# 真实 UDP 字节流实验结果（Gemini round-3 第一优先级，2026-12-16）

脚本：gemini_iter_20261216/scripts/udp_wire_exp.py；结果：results/udp_wire.json
12 GOP（sample/Johnny/FourPeople，3视频×4GOP），3种子，每条件36样本。
真 SCV1 packetize() 出 1172B×5+530B×1 的真实包；RS(8,6) 只对 payload 做 GF256 校验（2校验包自定义 RS01 头）；真实 127.0.0.1 UDP 收发；发送端按轨迹丢包。等 21 槽预算：BL_FEC 版 base6+parity2+enh13。

## R_dec（基础层完整恢复比例）
| 场景 | NoFEC | BL_FEC clustered | BL_FEC interleaved |
|---|---|---|---|
| iid10 | 0.583 | 1.000 | 0.917 |
| iid20 | 0.250 | 0.917 | 0.667 |
| ge10_b4 | 0.833 | 0.917 | 1.000 |
| ge20_b4 | 0.833 | 0.917 | 0.833 |

## 条件画质 PSNR（dB，可解码 GOP）
- iid10：NoFEC 18.77 / clustered 18.86 / interleaved 18.77
- iid20：NoFEC 19.01 / clustered 19.07 / interleaved 19.00
- ge10_b4：clustered 18.89 / interleaved 18.84
- ge20_b4：clustered 19.08 / interleaved 18.87

## 关键发现（诚实反例）
1. 真实 UDP 字节流下 clustered BL_FEC 在 iid10 达 R_dec=1.0（≥0.95 Go 线），块级仿真结论成立。
2. **物理层交织未如预期必胜**：iid 下交织反而降 R_dec（0.917<1.0、0.667<0.917）；GE 突发下 ge10 略好（1.0>0.917）但 ge20 更差（0.833<0.917）。可能原因：交织的 base 位置固定（0,2,5,8,11,14,17,20），与丢包轨迹无关，iid 下并未降低 base 暴露概率；GE 突发下是否受益取决于突发窗口落在哪些槽。样本仅36，需更大样本确认。
3. 样本量小（36），R_dec 只有 1/36 粒度，交织结论需谨慎。
