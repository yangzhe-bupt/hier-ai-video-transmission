"""导出期等价 patch：把 RelativePositionBias 的重复索引查表换成 F.embedding。

- 原实现：bias_table[position_index.reshape(-1)]  (advanced indexing with repeated idx)
- legacy ONNX exporter 会把它导成错误的 Gather/Scatter 组合（有 duplicated-index 警告）。
- F.embedding(idx, table) 数学等价于 table[idx]，ONNX 导出为单一 Gather，正确处理重复索引。
- 只改算子表示，不动权重数值，不改模型文件；仅在导出进程内生效。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_PATCHED = False


def patch_relative_position_bias():
    """返回 patch 报告 dict；幂等。"""
    global _PATCHED
    import sys
    # 模型构建时该模块已被 import，直接从 sys.modules 定位（避免路径歧义）。
    mod = None
    for name, m in list(sys.modules.items()):
        if m is not None and name.endswith("window_attention") and hasattr(m, "RelativePositionBias"):
            mod = m
            break
    if mod is None:
        import importlib
        mod = importlib.import_module("models.swin.window_attention")
    cls = mod.RelativePositionBias

    if not getattr(cls, "_sub2_patched", False):
        orig = cls.forward

        def forward_embedding(self):
            # 与原 self.bias_table[self.position_index.reshape(-1)] 完全等价
            bias = F.embedding(self.position_index.reshape(-1), self.bias_table)
            bias = bias.reshape(self.window_size ** 2, self.window_size ** 2, self.num_heads)
            return bias.permute(2, 0, 1).contiguous()

        cls._sub2_orig_forward = orig
        cls.forward = forward_embedding
        cls._sub2_patched = True
        _PATCHED = True
    return dict(patched=True, cls="RelativePositionBias", method="F.embedding -> ONNX Gather")
