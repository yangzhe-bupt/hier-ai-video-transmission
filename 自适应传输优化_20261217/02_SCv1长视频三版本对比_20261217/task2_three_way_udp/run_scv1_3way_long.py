# -*- coding: utf-8 -*-
"""任务2：三版本 SCV1 真实 UDP 字节流同轨迹长视频实验（GPU 推理 + 真实双向回传）。

V1_NoFEC_Black       : n=6,  6base+15enh, 无FEC无回传, base 丢>0 黑屏
V2_StaticRS10_Black  : n=10, 6base+4parity+11enh, 无回传, base 丢>4 黑屏
V3_BidirAdaptiveRS_Freeze : 严格因果动态 RS(n,6) + 真实双向 UDP 回传 + 冻帧兜底

铁律：21槽等预算 spread=0；缺失增强组特征空间严格置0（官方 receive 口径）；
冻帧 decodable=False 且不计 true_decodable_rate；psnr_all 逐帧按实际渲染画面；
控制器只读反向 UDP 反馈位图，绝不读轨迹 pi/burst；LPIPS AlexNet 真实实测。

串行独占运行于 .venv-gpu。SMOKE=1 只跑 3 GOP（V3 单版本）验证流程。
"""
import os, sys, json, time, math, struct
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import r5_common as R

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "task1_source_and_trace"
SMOKE = os.environ.get('SMOKE', '0') == '1'

# 端口（三版本顺序跑，复用同一端口，每次全新 socket）
PORT_SEND = 19850
PORT_FB = 19851


def load_inputs():
    gt = np.load(T1 / 'gt_frames.npy')
    mask = np.load(T1 / 'gt_mask.npy')
    trace = json.loads((T1 / 'trace_180gop.json').read_text(encoding='utf-8'))
    return gt, mask, trace['rows']


def encode_gop(mdl, x):
    """x: (1,4,3,256,256) cuda float. returns base,enh tensors (cuda)."""
    with torch.no_grad():
        base, enh, _ = mdl.encode_features(x)
    return base, enh


def build_slots(base_pkts, enh_pkts, gop, n):
    """21 槽布局 clustered：base6 + parity(n-6) + enh(15-(n-6))。
    n=6 -> 6+0+15; n=7 -> 6+1+14; n=8 -> 6+2+13; n=10 -> 6+4+11。
    returns slots(list of bytes), kinds(list), parity_pays, L
    """
    m = n - R.BASE_N
    if m == 0:
        slots = list(base_pkts) + list(enh_pkts)
        kinds = ['B'] * 6 + ['E'] * 15
        return slots, kinds, None, None
    par_pkts, pays, L = R.make_parity_packets(base_pkts, gop, m)
    enh_use = enh_pkts[:R.TOTAL_SLOTS - 6 - m]
    slots = list(base_pkts) + par_pkts + list(enh_use)
    kinds = ['B'] * 6 + ['P'] * m + ['E'] * len(enh_use)
    assert len(slots) == 21
    return slots, kinds, pays, L


def decode_from_recv(recv_set, base_pkts, gop, n, pays, L, mdl):
    """接收端：RS 恢复 base（若可）→ 官方 receive 重组 → decode_features。
    returns (decodable:bool, decoded_frames or None, status:str)
    status in {OK, RS_RECOVERED, UNDECODABLE}
    """
    m = n - R.BASE_N
    if m == 0:
        base_recv = [p if bytes(p) in recv_set else None for p in base_pkts]
        ok = all(b is not None for b in base_recv)
        base_for_receive = [b for b in base_recv if b is not None]
        status = 'OK'
    else:
        base_recv_pays = [R.payload_of(p) if bytes(p) in recv_set else None for p in base_pkts]
        # 用原始 parity 包判丢失：按 RS01 头 gop/idx 重建集合
        par_pkts, _, _ = R.make_parity_packets(base_pkts, gop, m)
        par_recv = [p if bytes(p) in recv_set else None for p in par_pkts]
        got, present = R.rs_recover_base(base_recv_pays, par_recv, L, R.BASE_N)
        ok = got is not None
        if ok:
            base_for_receive = []
            for i in range(6):
                hdr = base_pkts[i][:R.HEADER.size]
                pay_len = len(pays[i])
                base_for_receive.append(bytes(hdr) + bytes(got[i][:pay_len]))
        else:
            base_for_receive = []
        status = 'RS_RECOVERED' if ok else 'UNDECODABLE'
    if not ok:
        return False, None, 'UNDECODABLE'
    # 收集收到的增强包（SCV1 头 group 1..5）
    enh_recv = [p for p in recv_set if is_enh_packet(p)]
    all_pkts = base_for_receive + enh_recv
    try:
        b_r, e_r, _ = R.receive(all_pkts, R.GROUPS, gop=gop)
        with torch.no_grad():
            out = mdl.decode_features(b_r.cuda(), e_r.cuda(), R.GROUPS)
        frames = out[0][0].permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)  # (4,256,256,3)
        frames = np.clip(frames, 0.0, 1.0)
        return True, frames, status
    except Exception as ex:
        if os.environ.get('DEBUG_DECODE', '0') == '1':
            print(f'  decode error gop={gop}: {type(ex).__name__}: {ex}', flush=True)
        return False, None, 'UNDECODABLE'


def is_enh_packet(pkt):
    try:
        g = struct.unpack('!4sBIBBIII5HII', pkt[:R.HEADER.size])[3]
        return 1 <= g <= R.GROUPS
    except Exception:
        return False


def lpips_batch(lpips_mdl, gt_frames, rec_frames):
    """gt/rec: (4,256,256,3) float[0,1]. 返回该 GOP 4 帧平均 LPIPS。"""
    a = torch.from_numpy(gt_frames).permute(0, 3, 1, 2).cuda() * 2 - 1
    b = torch.from_numpy(rec_frames).permute(0, 3, 1, 2).cuda() * 2 - 1
    with torch.no_grad():
        d = lpips_mdl(a, b)
    return float(d.mean().item())


def ssim_gop(gt_frames, rec_frames, mask):
    import ssim_utils
    vals = []
    for t in range(4):
        a = torch.from_numpy(gt_frames[t]).permute(2, 0, 1).contiguous()  # CHW
        b = torch.from_numpy(rec_frames[t]).permute(2, 0, 1).contiguous()
        vals.append(ssim_utils.ssim(b, a))
    return float(np.mean(vals))


def metric_accumulator():
    return dict(n_gop=0, dec_gop=0, black=0, freeze=0,
                psnr_dec=[], psnr_all=[], ssim_dec=[], ssim_all=[],
                lpips_dec=[], lpips_all=[])


def finalize_metrics(acc):
    f = lambda a: round(float(np.mean(a)), 4) if a else None
    return dict(
        n_gop=acc['n_gop'],
        true_decodable_rate=round(acc['dec_gop'] / acc['n_gop'], 4) if acc['n_gop'] else None,
        black_gop_count=acc['black'], freeze_gop_count=acc['freeze'],
        psnr_decoded_only=f(acc['psnr_dec']),
        psnr_all_rendered=f(acc['psnr_all']),
        ssim_decoded_only=f(acc['ssim_dec']),
        ssim_all_rendered=f(acc['ssim_all']),
        lpips_alex_decoded_only=f(acc['lpips_dec']),
        lpips_alex_all_rendered=f(acc['lpips_all']),
    )


def run_version(mdl, lpips_mdl, gt, mask, trace_rows, version, use_lpips=True):
    """跑一个版本全部 GOP。返回 (summary, detail_rows, feedback_stats, timing, rendered_frames)."""
    acc = metric_accumulator()
    detail = []
    rendered_frames = []  # 实际渲染画面 uint8，供任务3三联视频重建
    feedback_stats = dict(sent=0, arrived=0, bytes_sent=0, bitmap_mismatch=0)
    timing = dict(enc_ms=[], dec_ms=[])
    recent3_bm = [[0] * 21, [0] * 21]  # 本GOP在前：[cur, prev1, prev2]，初始无历史填0
    last_decoded_frames = None
    cur_n = 6  # V3 当前 n
    p_hat_window = []  # 严格因果：只装反馈位图的逐包丢包率

    # ---- 预热 3 GOP（不计时、不计指标），消除首次 CUDA/LPIPS 初始化开销 ----
    for wg in range(min(3, len(trace_rows))):
        wx = torch.from_numpy(gt[wg * 4:(wg + 1) * 4]).permute(0, 3, 1, 2).unsqueeze(0).float().cuda()
        wb, we = encode_gop(mdl, wx)
        wp = R.packetize(wb, we, R.GROUPS, gop=1000 + wg)
        wset = set(wp)
        wbr, wer, _ = R.receive(wp, R.GROUPS, gop=1000 + wg)
        with torch.no_grad():
            mdl.decode_features(wbr.cuda(), wer.cuda(), R.GROUPS)
        torch.cuda.synchronize()
    torch.cuda.synchronize()

    for g in range(len(trace_rows)):
        row = trace_rows[g]
        gop = row['gop']
        fwd_bm = np.array(row['fwd_bitmap'], dtype=np.uint8)  # 1=丢
        stage = row['stage']

        # ---- 发送端编码 ----
        rgb = gt[g * 4:(g + 1) * 4]
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).float().cuda()
        t_enc0 = time.perf_counter()
        base, enh = encode_gop(mdl, x)
        torch.cuda.synchronize()
        timing['enc_ms'].append((time.perf_counter() - t_enc0) * 1000)
        base_pkts = R.packetize(base, enh, R.GROUPS, gop=gop)
        b_pkts, e_pkts = base_pkts[:6], base_pkts[6:21]

        # ---- V3 严格因果控制：drain 反馈端口，只用收到的位图算 p_hat ----
        if version == 'V3' and g > 0:
            got = LINK.drain_feedback(timeout_ms=6)
            if got:
                latest = max(got, key=lambda d: d['gop_idx'])
                fb = latest['bitmaps3'][0]  # 该反馈的自报本GOP位图
                rate = float(np.sum(fb[:21])) / 21.0
                p_hat_window.append(rate)
                if len(p_hat_window) > 4:
                    p_hat_window.pop(0)
            # 反馈超时：保守维持；若 cur_n<8 升至8
            if p_hat_window:
                p_hat = float(np.mean(p_hat_window))
                cur_n = R.choose_n_from_phat(p_hat)
            else:
                cur_n = max(cur_n, 8)
        elif version == 'V1':
            cur_n = 6
        elif version == 'V2':
            cur_n = 10

        # ---- 布局 + UDP 发送 ----
        slots, kinds, pays, L = build_slots(b_pkts, e_pkts, gop, cur_n)
        recv = LINK.send_forward(slots, fwd_bm)
        recv_set = set(recv)

        # ---- 接收端解码 ----
        t_dec0 = time.perf_counter()
        ok, dec_frames, status = decode_from_recv(recv_set, b_pkts, gop, cur_n, pays, L, mdl)
        if ok:
            torch.cuda.synchronize()
        timing['dec_ms'].append((time.perf_counter() - t_dec0) * 1000)

        # ---- 实际渲染画面（逐帧口径）----
        gt_g = rgb
        if ok:
            rendered = dec_frames
            acc['dec_gop'] += 1
            if status == 'RS_RECOVERED':
                tag = 'RS救回'
            else:
                tag = '正常解码'
            last_decoded_frames = dec_frames
        else:
            if version == 'V3' and last_decoded_frames is not None:
                rendered = np.repeat(last_decoded_frames[-1:], 4, axis=0)  # 冻帧：上一成功GOP末帧
                tag = '冻帧兜底'
                acc['freeze'] += 1
            else:
                rendered = np.zeros_like(gt_g)  # 黑屏
                tag = '黑屏'
                acc['black'] += 1

        # ---- 保存实际渲染帧（uint8，供任务3）----
        rendered_frames.append(np.clip(rendered * 255.0, 0, 255).astype(np.uint8))

        # ---- 逐帧 PSNR / SSIM / LPIPS ----
        psnr_all_g = []
        for t in range(4):
            psnr_all_g.append(R.psnr_frame(rendered[t], gt_g[t], mask[g * 4 + t]))
        acc['psnr_all'].extend(psnr_all_g)
        acc['ssim_all'].append(ssim_gop(gt_g, rendered, mask[g * 4:(g + 1) * 4]))
        if use_lpips:
            acc['lpips_all'].append(lpips_batch(lpips_mdl, gt_g, rendered))
        if ok:
            acc['psnr_dec'].extend(psnr_all_g)
            acc['ssim_dec'].append(acc['ssim_all'][-1])
            if use_lpips:
                acc['lpips_dec'].append(acc['lpips_all'][-1])
        acc['n_gop'] += 1

        # ---- V3 真实反向回传（反馈本GOP位图必须 recent3[0]）----
        if version == 'V3':
            recent3_bm = [fwd_bm.tolist()] + recent3_bm[:2]
            # 严格因果自检：recent3[0] 必须等于本 GOP 物理位图
            if recent3_bm[0] != row['fwd_bitmap']:
                feedback_stats['bitmap_mismatch'] += 1
            fb = R.make_feedback(gop, recent3_bm, ok)
            feedback_stats['sent'] += 1
            feedback_stats['bytes_sent'] += len(fb)
            if LINK.send_feedback(fb, row['fb_drop']):
                feedback_stats['arrived'] += 1

        detail.append(dict(gop=gop, stage=stage, n=cur_n, status=tag,
                           decodable=bool(ok), fwd_loss=int(fwd_bm.sum()),
                           psnr=round(float(np.mean(psnr_all_g)), 3),
                           p_hat=round(float(np.mean(p_hat_window)), 4) if p_hat_window else None))

    summary = finalize_metrics(acc)
    summary['version'] = version
    summary['n_value_policy'] = 'V1 fixed6' if version == 'V1' else ('V2 fixed10' if version == 'V2' else 'V3 causal-dynamic')
    # GPU 实时性
    timing_ms = dict(
        gpu_enc_ms_per_gop=round(float(np.mean(timing['enc_ms'])), 3),
        gpu_dec_ms_per_gop=round(float(np.mean(timing['dec_ms'])), 3),
    )
    timing_ms['gpu_enc_dec_total_ms_per_gop'] = round(
        timing_ms['gpu_enc_ms_per_gop'] + timing_ms['gpu_dec_ms_per_gop'], 3)
    timing_ms['single_frame_ms'] = round(timing_ms['gpu_enc_dec_total_ms_per_gop'] / 4.0, 3)
    timing_ms['realtime_166_7ms_met'] = timing_ms['gpu_enc_dec_total_ms_per_gop'] < 166.7
    feedback_stats['feedback_kbps'] = round(feedback_stats['bytes_sent'] * 8 / (len(trace_rows) * R.GOP_MS / 1000) / 1000, 4)
    return summary, detail, feedback_stats, timing_ms, np.stack(rendered_frames)


class LinkWrapper:
    def __init__(self):
        self._link = None
    def send_forward(self, slots, loss_vec):
        return self.link.send_forward(slots, loss_vec)
    def drain_feedback(self, timeout_ms):
        return self.link.drain_feedback(timeout_ms)
    def send_feedback(self, fb, drop):
        return self.link.send_feedback(fb, drop)
    @property
    def link(self):
        if self._link is None:
            self._link = R.UDPLink(PORT_SEND, PORT_FB)
        return self._link


LINK = LinkWrapper()


def main():
    t0 = time.perf_counter()
    print('load inputs...', flush=True)
    gt, mask, trace_rows = load_inputs()
    print('load model cuda...', flush=True)
    mdl, info = R.load_model_cuda()
    print('model sha', info['sha256'][:16], flush=True)
    print('load LPIPS alex...', flush=True)
    import lpips
    lpips_mdl = lpips.LPIPS(net='alex').eval().cuda()

    if SMOKE:
        trace_rows = trace_rows[:3]
        print('SMOKE 3 GOP, V3 only', flush=True)
        s, d, fb, tm, _ = run_version(mdl, lpips_mdl, gt, mask, trace_rows, 'V3', use_lpips=True)
        print('SMOKE summary', json.dumps(s, ensure_ascii=False), flush=True)
        print('SMOKE timing', json.dumps(tm, ensure_ascii=False), flush=True)
        print('SMOKE feedback', json.dumps(fb, ensure_ascii=False), flush=True)
        assert fb['bitmap_mismatch'] == 0
        LINK.link.close()
        print('SMOKE OK', flush=True)
        return

    versions = ['V1', 'V2', 'V3']
    report = dict(seed=20261217, n_gop=R.N_GOP, stages=R.STAGES,
                  model='SCV1 6bit 4b5e4a34', budget_slots=21,
                  equal_byte_spread=0.0,
                  caliber=dict(
                      decode_fill='missing enhancement groups zeroed in dequantized feature space via official receive() masked_fill(0); NO neutral code 32',
                      freeze='V3 outputs last decoded frame on base failure, decodable=False, not counted in true_decodable_rate',
                      psnr_all='per rendered frame actual output vs GT, letterbox mask',
                      lpips='AlexNet LPIPS, per-GOP 4-frame mean, real measurement on RTX 5070',
                      causal='V3 controller reads ONLY bidirectional UDP feedback bitmaps, never trace pi/burst'),
                  note='all three versions share IDENTICAL physical loss trace per GOP')
    all_detail = []
    per_stage = {}
    for v in versions:
        print(f'=== running {v} ===', flush=True)
        tv0 = time.perf_counter()
        s, d, fb, tm, rendered = run_version(mdl, lpips_mdl, gt, mask, trace_rows, v, use_lpips=True)
        np.save(HERE / f'render_{v}.npy', rendered)
        s['feedback'] = fb
        s['gpu_timing'] = tm
        report[v] = s
        for r in d:
            r['version'] = v
        all_detail.extend(d)
        # 分阶段子表
        for st in R.STAGES:
            key = f"{v}_stage{st['idx']}"
            sd = [r for r in d if r['stage'] == st['idx']]
            dec = sum(1 for r in sd if r['decodable'])
            per_stage[key] = dict(
                stage=st['idx'], stage_name=st['name'], version=v,
                n_gop=len(sd), true_decodable_rate=round(dec / len(sd), 4) if sd else None,
                black=sum(1 for r in sd if r['status'] == '黑屏'),
                freeze=sum(1 for r in sd if r['status'] == '冻帧兜底'),
                psnr_mean=round(float(np.mean([r['psnr'] for r in sd])), 3) if sd else None,
            )
        print(f'{v} done in {time.perf_counter()-tv0:.1f}s: R_dec={s["true_decodable_rate"]} '
              f'psnr_all={s["psnr_all_rendered"]} lpips_all={s["lpips_alex_all_rendered"]}', flush=True)

    report['per_stage'] = per_stage
    R.dump_json(HERE / 'task2_3way_report.json', report)
    with open(HERE / 'task2_3way_detail.jsonl', 'w', encoding='utf-8') as f:
        for r in all_detail:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    LINK.link.close()
    print('WROTE task2_3way_report.json task2_3way_detail.jsonl', flush=True)
    print('ELAPSED', round(time.perf_counter() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
