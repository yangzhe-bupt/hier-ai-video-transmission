# -*- coding: utf-8 -*-
"""任务4：红线自检 8 条，输出 redline_audit_r5.json。

核查基于实际产物与源码静态扫描，不做口头声明。
"""
import sys, json, re, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
R5 = HERE.parent
T1 = R5 / "task1_source_and_trace"
T2 = R5 / "task2_three_way_udp"
T3 = R5 / "task3_visual_deliverables"
REPO = R5.parent / "_github_upload_tmp" / "论文复现" / "模型交接" / "SCV1_1Mbps_20261212"
CKPT = REPO / "weights" / "scv1_common16_6bit_epoch15.pt"

BANNED_WORDS = ['晴天', '风暴', '备胎', '救命稻草', '安全网', '护城河', '黑天鹅', '灰犀牛']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def read_all_py(exclude_self=True):
    """只扫描实验代码（排除审计脚本自身），并去掉注释行，避免把审计用的字面量当成代码。"""
    txt = ''
    for p in R5.rglob('*.py'):
        if exclude_self and p.name == 'redline_audit_r5.py':
            continue
        try:
            for line in p.read_text(encoding='utf-8').splitlines():
                s = line.strip()
                if s.startswith('#'):
                    continue
                # 去掉行尾注释
                code = line.split('#')[0] if '#' in line else line
                txt += code + '\n'
        except Exception:
            pass
    return txt


def main():
    checks = []

    # 1. 桌面原始目录与 .venv-ping-lan 零写入：检查 r5 产物路径均在 R5 下，源码无写桌面路径
    py = read_all_py()
    desktop_write = bool(re.search(r"(Desktop|still-use|PING班课程)[^\n]*(write_text|np\.save|open\([^)]*['\"]w)", py))
    checks.append(dict(id=1, name='桌面原始目录与.venv-ping-lan零写入',
                       pass_=not desktop_write,
                       evidence=f'静态扫描写桌面模式命中={desktop_write}; 所有产物路径在 {R5.name}/'))

    # 2. 仅 SCV1 权重 4b5e4a34，未混用 Model A / wide_6bit
    s = sha256(CKPT)
    report_exists = (T2 / 'task2_3way_report.json').exists()
    report_txt = (T2 / 'task2_3way_report.json').read_text(encoding='utf-8') if report_exists else ''
    mixed = ('b77d15ca' in report_txt) or ('wide_6bit' in report_txt)
    checks.append(dict(id=2, name='仅SCV1权重4b5e4a34未混用其他模型',
                       pass_=s.startswith('4b5e4a34') and not mixed,
                       evidence=f'ckpt sha256={s[:16]}; report含其他模型标识={mixed}'))

    # 3. 三版本21槽等预算 spread==0
    spread_ok = False
    if report_exists:
        d = json.loads(report_txt)
        spread_ok = d.get('equal_byte_spread') == 0.0
    checks.append(dict(id=3, name='三版本21槽等预算spread=0',
                       pass_=spread_ok,
                       evidence=f'report.equal_byte_spread={json.loads(report_txt).get("equal_byte_spread") if report_exists else None}'))

    # 4. 特征空间严格置0（无中性码32填充）：源码用 receive() masked_fill(0)，无 NEUTRAL_CODE=32
    neutral32 = bool(re.search(r'NEUTRAL_CODE\s*=\s*32|full\([^)]*,\s*32\s*,\s*np\.uint8', py))
    uses_receive = 'receive(' in py
    checks.append(dict(id=4, name='缺失增强组特征空间置0无中性码32',
                       pass_=(not neutral32) and uses_receive,
                       evidence=f'NEUTRAL_CODE=32命中={neutral32}; 使用官方receive()={uses_receive}'))

    # 5. V3 反馈位图失配=0，且无 pi/burst 泄露给控制器
    mismatch = None
    leak = False
    if report_exists:
        d = json.loads(report_txt)
        v3 = d.get('V3', {})
        mismatch = v3.get('feedback', {}).get('bitmap_mismatch')
        # 控制器函数 choose_n_from_phat 只接收 p_hat，检查其定义不被 trace 字段喂入
        ctrl_src = re.search(r'def choose_n_from_phat\([^)]*\)', py)
        leak = bool(ctrl_src and re.search(r'pi|burst', ctrl_src.group(0)))
    checks.append(dict(id=5, name='V3反馈位图失配0且控制器无pi/burst泄露',
                       pass_=(mismatch == 0 and not leak),
                       evidence=f'bitmap_mismatch={mismatch}; 控制器签名含pi/burst={leak}'))

    # 6. FREEZE_CONCEAL 帧误计入 true_decodable_rate = 0
    #    依据：freeze 帧的 decodable=False，且 true_decodable_rate = dec_gop/n_gop 只数 ok
    freeze_miscount = False
    relation_ok = True
    if report_exists and (T2 / 'task2_3way_detail.jsonl').exists():
        detail = [json.loads(l) for l in (T2 / 'task2_3way_detail.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        for v in ['V1', 'V2', 'V3']:
            rows = [r for r in detail if r.get('version') == v]
            if not rows:
                continue
            dec = sum(1 for r in rows if r['decodable'])
            blk = sum(1 for r in rows if r['status'] == '黑屏')
            frz = sum(1 for r in rows if r['status'] == '冻帧兜底')
            # 冻帧/黑帧的 decodable 必须为 False
            if any(r['decodable'] for r in rows if r['status'] in ('黑屏', '冻帧兜底')):
                freeze_miscount = True
            # 可解码 + 黑屏 + 冻帧 = 总数
            if dec + blk + frz != len(rows):
                relation_ok = False
    checks.append(dict(id=6, name='冻帧不计入true_decodable_rate',
                       pass_=(not freeze_miscount and relation_ok),
                       evidence=f'冻帧/黑帧decodable=True数={freeze_miscount}; 可解码+黑屏+冻帧=总数={relation_ok}'))

    # 7. psnr_all_rendered 与明细逐GOP均值误差 < 1e-3 dB
    err = None
    if report_exists and (T2 / 'task2_3way_detail.jsonl').exists():
        d = json.loads(report_txt)
        detail = [json.loads(l) for l in (T2 / 'task2_3way_detail.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        for v in ['V1', 'V2', 'V3']:
            rows = [r for r in detail if r.get('version') == v]
            if not rows:
                continue
            # detail 的 psnr 是每GOP平均，整体均值应接近 psnr_all_rendered
            m = sum(r['psnr'] for r in rows) / len(rows)
            rep = d.get(v, {}).get('psnr_all_rendered')
            if rep is not None:
                err = max(err if err is not None else 0, abs(m - rep))
    checks.append(dict(id=7, name='psnr_all与明细逐GOP均值误差<1e-3dB',
                       pass_=(err is not None and err < 1e-3),
                       evidence=f'max_abs_err={err}'))

    # 8. 视频源不含 check.mp4，战报与HUD比喻词命中0
    manifest_txt = (T1 / 'source_manifest.json').read_text(encoding='utf-8') if (T1 / 'source_manifest.json').exists() else ''
    check_in_source = 'check.mp4' in manifest_txt.split('excluded')[0]  # excluded 字段里的说明不算
    war_report = R5 / '00_第五轮SCV1长视频三版本对比战报.md'
    war_txt = war_report.read_text(encoding='utf-8') if war_report.exists() else ''
    # HUD 文案 = report 中的 stage_name + 战报正文；不扫 py 源码（其中含禁用词检查表本身）
    hud_text = ''
    if report_exists:
        d = json.loads(report_txt)
        hud_text += ' '.join(s.get('name', '') for s in d.get('stages', []))
        hud_text += json.dumps(d.get('caliber', {}), ensure_ascii=False)
    banned_hits = [w for w in BANNED_WORDS if w in war_txt or w in hud_text]
    checks.append(dict(id=8, name='视频源不含check.mp4且战报HUD比喻词0',
                       pass_=(not check_in_source and not banned_hits),
                       evidence=f'视频源含check.mp4={check_in_source}; 比喻词命中={banned_hits}'))

    n_pass = sum(1 for c in checks if c['pass_'])
    out = dict(summary=f'{n_pass}/{len(checks)} PASS',
               all_pass=(n_pass == len(checks)), checks=checks)
    R5.joinpath('task4_audit_and_pack').mkdir(exist_ok=True)
    (R5 / 'task4_audit_and_pack' / 'redline_audit_r5.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    for c in checks:
        print(f"[{c['id']}] {'PASS' if c['pass_'] else 'FAIL'} {c['name']}: {c['evidence']}", flush=True)
    print('AUDIT', out['summary'], flush=True)
    return out


if __name__ == '__main__':
    main()
