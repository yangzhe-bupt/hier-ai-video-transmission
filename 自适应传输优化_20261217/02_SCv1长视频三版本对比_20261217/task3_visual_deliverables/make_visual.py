# -*- coding: utf-8 -*-
"""任务3：30 秒三联同屏对比视频 + 分阶段趋势图。

依赖任务2产物：task2_three_way_udp/render_V1.npy / render_V2.npy / render_V3.npy
（各 180 GOP x 4 帧 uint8 256x256x3 实际渲染画面）、task2_3way_detail.jsonl、report.json。

三联：左 V1 无FEC黑屏 / 中 V2 固定RS10 / 右 V3 动态双向回传冻帧。
HUD 用 PIL + 微软雅黑绘制中文，顶部全局条 + 三屏状态条，工程直白文字，无比喻。
"""
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
T2 = HERE.parent / "task2_three_way_udp"

BANNED = ['晴天', '风暴', '备胎', '救命稻草', '安全网', '护城河', '黑天鹅', '灰犀牛']
FONT_CANDIDATES = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']


def resolve_font_path():
    try:
        from matplotlib import font_manager as fm
        for name in FONT_CANDIDATES:
            try:
                return fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            except Exception:
                continue
    except Exception:
        pass
    return None


def read_detail():
    rows = []
    with open(T2 / 'task2_3way_detail.jsonl', encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def stage_name(gop):
    if gop < 36: return '阶段1: 0%丢包(平稳)'
    if gop < 72: return '阶段2: 10%随机丢包'
    if gop < 120: return '阶段3: 20%突发丢包(L=4)'
    if gop < 150: return '阶段4: 0%丢包(恢复)'
    return '阶段5: 15%混合丢包(L=3)'


def font(size):
    try:
        fp = resolve_font_path()
        if fp:
            return ImageFont.truetype(fp, size)
    except Exception:
        pass
    return ImageFont.load_default()


def render_video():
    v1 = np.load(T2 / 'render_V1.npy').reshape(-1, 256, 256, 3)
    v2 = np.load(T2 / 'render_V2.npy').reshape(-1, 256, 256, 3)
    v3 = np.load(T2 / 'render_V3.npy').reshape(-1, 256, 256, 3)
    assert v1.shape[0] == 720
    detail = read_detail()
    meta = {(r['version'], r['gop']): r for r in detail}

    W, H = 256, 256
    top_h, bot_h = 52, 74
    fw, fh = W * 3, H + top_h + bot_h
    out = HERE / '06_SCV1长视频30秒三版本对比_左无保护_中固定RS10_右动态双向回传冻帧.mp4'
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), 24, (fw, fh))
    assert wr.isOpened()
    f_title = font(18); f_sub = font(15); f_state = font(15)

    fb_cum = 0
    for f in range(720):
        gop = f // 4
        panel = Image.new('RGB', (fw, fh), (26, 26, 26))
        d = ImageDraw.Draw(panel)
        for i, arr in enumerate([v1, v2, v3]):
            panel.paste(Image.fromarray(arr[f]), (i * W, top_h))

        # 顶部全局条
        m0, s0 = divmod(int(f / 24.0), 60)
        d.text((8, 4), f'{m0:02d}:{s0:02d} / 00:30', font=f_title, fill=(255, 255, 255))
        d.text((150, 4), stage_name(gop), font=f_title, fill=(120, 210, 255))
        fwd_loss = meta[('V1', gop)]['fwd_loss']
        d.text((8, 28), f'GOP {gop}/180', font=f_sub, fill=(190, 190, 190))
        d.text((150, 28), f'本组物理丢包 {fwd_loss}/21', font=f_sub, fill=(190, 190, 190))

        labels = [('V1', 'V1 无FEC黑屏'), ('V2', 'V2 固定RS(10,6)'), ('V3', 'V3 动态RS+双向回传+冻帧')]
        for i, (vk, title) in enumerate(labels):
            r = meta[(vk, gop)]
            x0 = i * W + 6
            y0 = top_h + H + 3
            n = r['n']
            enh_groups = 5 if n == 6 else (4 if n in (7, 8) else 3)
            enh_slots = 21 - n
            d.text((x0, y0), title, font=f_state, fill=(255, 220, 120))
            d.text((x0, y0 + 20), f'n={n}  RS({n},6)  增强{enh_groups}组/{enh_slots}槽', font=f_sub, fill=(200, 200, 200))
            d.text((x0, y0 + 38), f'PSNR {r["psnr"]:.1f}dB  {r["status"]}', font=f_sub, fill=(200, 255, 200))
            if vk == 'V3':
                fb_cum += 43
                p_hat = r.get('p_hat')
                ptxt = f'{p_hat:.3f}' if p_hat is not None else '-'
                d.text((x0, y0 + 56), f'回传累计 {fb_cum}B  p_hat={ptxt}', font=f_sub, fill=(160, 200, 255))

        wr.write(cv2.cvtColor(np.array(panel), cv2.COLOR_RGB2BGR))
    wr.release()
    for b in BANNED:
        assert b not in out.name
    print('WROTE', out.name, 'frames 720', flush=True)
    return out


def make_timeline():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fp = resolve_font_path()
    if fp and Path(fp).exists():
        fm.fontManager.addfont(fp)
        plt.rcParams['font.family'] = fm.FontProperties(fname=fp).get_name()
    plt.rcParams['axes.unicode_minus'] = False

    detail = read_detail()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
    shades = [(0, 36, '#eaf7ea'), (36, 72, '#fff4d6'), (72, 120, '#ffe0e0'),
              (120, 150, '#eaf7ea'), (150, 180, '#fff0dc')]
    colors = {'V1': '#d62728', 'V2': '#ff7f0e', 'V3': '#1f77b4'}
    for ax in (ax1, ax2):
        for a, b, c in shades:
            ax.axvspan(a, b, color=c, alpha=0.5, lw=0)
    for vk in ['V1', 'V2', 'V3']:
        rows = [r for r in detail if r['version'] == vk]
        ax1.plot([r['gop'] for r in rows], [r['psnr'] for r in rows],
                 label=vk, color=colors[vk], lw=1.0, alpha=0.85)
    ax1.set_ylabel('每 GOP 平均 PSNR (dB)')
    ax1.set_title('SCV1 30秒三版本对比：逐 GOP PSNR（底色为5阶段）')
    ax1.legend(loc='lower right'); ax1.grid(alpha=0.3)

    v3 = [r for r in detail if r['version'] == 'V3']
    xs = [r['gop'] for r in v3]
    ax2.step(xs, [r['n'] for r in v3], where='post', color='#1f77b4', lw=1.5, label='V3 n 值 RS(n,6)')
    ax2.plot(xs, [r['fwd_loss'] for r in v3], color='#888', lw=0.8, alpha=0.6, label='当组物理丢包数/21')
    ax2.set_ylabel('n / 丢包数'); ax2.set_xlabel('GOP 编号 (30秒, 24fps)')
    ax2.legend(loc='upper right'); ax2.grid(alpha=0.3); ax2.set_xlim(0, 180)
    for a, b, name in [(0, 36, 'S1 0%'), (36, 72, 'S2 10%iid'), (72, 120, 'S3 20%GE'),
                       (120, 150, 'S4 0%'), (150, 180, 'S5 15%GE')]:
        ax1.text((a + b) / 2, ax1.get_ylim()[1] * 0.97, name, ha='center', va='top', fontsize=8)
    plt.tight_layout()
    out = HERE / 'scv1_30s_timeline_compare.png'
    plt.savefig(out, dpi=130, bbox_inches='tight'); plt.close()
    print('WROTE', out.name, flush=True)
    return out


if __name__ == '__main__':
    render_video()
    make_timeline()
    print('TASK3 DONE', flush=True)
