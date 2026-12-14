"""r3 子Agent2 共享上下文：只读引用既有资产，统一 sys.path 与线程数。

- 桌面原始目录只读；本目录内脚本只写 opt_sprint_r3_20261212/sub2_enc_and_longgop/。
- 本模块不写任何文件，仅负责定位只读资产与导入。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

WORKSPACE = Path("E:/PING_6G_AI_Codec_20261209")
DESKTOP = WORKSPACE / "_桌面主副本_PING班课程"
SCRIPTS = WORKSPACE / "overnight_iter_20261210/scripts"
R2_ENTROPY = WORKSPACE / "opt_sprint_r2_20261211/sub2_entropy_v2"
SUB2_SPEED = WORKSPACE / "opt_sprint_20261211/sub2_speed"
TIER_PROBE = WORKSPACE / "层次化研究/tier_probe"
HERE = Path(__file__).resolve().parent

for _p in (str(SCRIPTS), str(R2_ENTROPY), str(SUB2_SPEED), str(TIER_PROBE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

torch.set_num_threads(8)

import common as C  # noqa: E402
import best_entropy_v2 as E  # noqa: E402
from adaptive import codec  # noqa: E402

VIDEOS = ("reference", "sample", "Johnny", "FourPeople")
DECODER_ONNX = SUB2_SPEED / "decoder.onnx"
CACHE = C.BASE / "data/cache"


def dump_json(path, obj):
    from pathlib import Path
    Path(path).write_text(
        __import__("json").dumps(obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
