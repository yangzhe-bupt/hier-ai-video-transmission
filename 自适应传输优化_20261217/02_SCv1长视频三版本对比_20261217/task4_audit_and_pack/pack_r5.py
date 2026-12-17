# -*- coding: utf-8 -*-
"""打包第五轮验收包：战报 + 全部JSON/JSONL报告 + 折线图 + 核心脚本。
不含 30 秒对比视频（单独保留在 task3_visual_deliverables/），不含大 npy 缓存。
"""
import zipfile
from pathlib import Path

R5 = Path(__file__).resolve().parents[1]
OUT = R5.parent / 'Gemini验收包_第五轮SCV1长视频对比_20261217.zip'

items = [
    R5 / '00_第五轮SCV1长视频三版本对比战报.md',
    R5 / 'r5_common.py',
    R5 / 'rs_fec.py',
    R5 / 'ssim_utils.py',
    R5 / 'task1_source_and_trace' / 'prepare_source_trace.py',
    R5 / 'task1_source_and_trace' / 'source_manifest.json',
    R5 / 'task1_source_and_trace' / 'trace_180gop.json',
    R5 / 'task2_three_way_udp' / 'run_scv1_3way_long.py',
    R5 / 'task2_three_way_udp' / 'task2_3way_report.json',
    R5 / 'task2_three_way_udp' / 'task2_3way_detail.jsonl',
    R5 / 'task3_visual_deliverables' / 'make_visual.py',
    R5 / 'task3_visual_deliverables' / 'scv1_30s_timeline_compare.png',
    R5 / 'task4_audit_and_pack' / 'redline_audit_r5.py',
    R5 / 'task4_audit_and_pack' / 'redline_audit_r5.json',
]
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in items:
        assert p.exists(), f'missing {p}'
        z.write(p, p.relative_to(R5))
print('WROTE', OUT.name, 'files', len(items), 'size', OUT.stat().st_size, 'bytes')
with zipfile.ZipFile(OUT) as z:
    for n in z.namelist():
        print(' ', n)
