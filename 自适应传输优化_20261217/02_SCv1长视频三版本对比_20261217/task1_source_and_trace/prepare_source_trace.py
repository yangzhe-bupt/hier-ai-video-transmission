# -*- coding: utf-8 -*-
"""任务1：准备 30 秒真实视频源 + 五阶段动态网络轨迹。

产物：task1_source_and_trace/
  source_manifest.json   视频源、SHA256、GOP 范围、letterbox 口径
  trace_180gop.json      180 GOP 五阶段轨迹：正向 21 槽位图 + 反向反馈丢包位
  gt_frames.npy          720 帧 letterbox float RGB (720,256,256,3)
  gt_mask.npy            (720,256,256) bool

烟雾测试：SMOKE=1 时只处理 3 GOP，不写正式 trace，核验接口耗时。
"""
import os, sys, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import r5_common as R

OUT = Path(__file__).resolve().parent
SMOKE = os.environ.get('SMOKE', '0') == '1'


def main():
    t0 = time.perf_counter()
    n = 12 if SMOKE else R.N_FRAME  # 烟雾：3 GOP=12 帧
    frames = R.read_all_frames(R.VIDEO, n=n)
    gt, mask = R.letterbox(frames)
    print(f'read+letterbox {n} frames in {time.perf_counter()-t0:.2f}s', flush=True)
    if SMOKE:
        # 烟雾只核验形状与内容变化，不写产物
        print('SMOKE shapes', gt.shape, mask.shape, 'frame-mean range',
              round(float(gt.mean((1,2,3)).min()), 3), round(float(gt.mean((1,2,3)).max()), 3), flush=True)
        assert gt.shape == (12, 256, 256, 3) and mask.shape == (12, 256, 256)
        print('SMOKE OK', flush=True)
        return

    np.save(OUT / 'gt_frames.npy', gt)
    np.save(OUT / 'gt_mask.npy', mask)

    sha = R.sha256_of(R.VIDEO)
    manifest = dict(
        source=str(R.VIDEO), sha256=sha, fps=R.FPS,
        total_frames=len(frames), total_gop=len(frames)//4,
        start_gop=0, end_gop=len(frames)//4 - 1,
        excluded='check.mp4 (never used)',
        content_note='real continuous non-repeating frames, first 720 frames of 3-min patrol video',
        letterbox='resize preserving aspect to fit 256x256, pad black, mask marks valid region',
        frame_shape=[256, 256, 3],
    )
    R.dump_json(OUT / 'source_manifest.json', manifest)

    rng = np.random.default_rng(20261217)
    rows = []
    for g in range(R.N_GOP):
        s = R.stage_of_gop(g)
        if s['kind'] == 'zero':
            fwd = np.zeros(R.TOTAL_SLOTS, dtype=np.uint8)
        elif s['kind'] == 'iid':
            fwd = R.iid_loss_vec(R.TOTAL_SLOTS, s['loss'], rng)
        elif s['kind'] == 'ge':
            fwd = R.ge_loss_vec(R.TOTAL_SLOTS, s['loss'], s['burst'], rng)
        else:
            raise ValueError(s['kind'])
        # 反向反馈包：按同阶段丢包率 iid 生成（反馈是独立 UDP 包）
        fb_drop = int(rng.random() < s['loss']) if s['loss'] > 0 else 0
        rows.append(dict(gop=g, stage=s['idx'], stage_name=s['name'],
                         fwd_bitmap=[int(x) for x in fwd], fwd_loss_count=int(fwd.sum()),
                         fb_drop=fb_drop))
    trace = dict(seed=20261217, n_gop=R.N_GOP, slots=R.TOTAL_SLOTS,
                 stages=R.STAGES,
                 note='fwd_bitmap: 1=packet lost at sender, 21 slots; fb_drop: 1=feedback UDP lost',
                 fairness='V1/V2/V3 share IDENTICAL physical fwd_bitmap per GOP',
                 rows=rows)
    R.dump_json(OUT / 'trace_180gop.json', trace)

    # 摘要统计
    for s in R.STAGES:
        rr = [r for r in rows if r['stage'] == s['idx']]
        avg = float(np.mean([r['fwd_loss_count'] for r in rr]))
        print(f"stage{s['idx']} {s['name']}: gops={len(rr)} avg_fwd_loss={avg:.2f}/21 "
              f"fb_drop={sum(r['fb_drop'] for r in rr)}", flush=True)
    print('WROTE source_manifest.json trace_180gop.json gt_frames.npy gt_mask.npy', flush=True)
    print('ELAPSED', round(time.perf_counter() - t0, 2), 's', flush=True)


if __name__ == '__main__':
    main()
