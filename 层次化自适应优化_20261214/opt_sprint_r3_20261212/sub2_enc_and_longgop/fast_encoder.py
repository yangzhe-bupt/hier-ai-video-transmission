"""子Agent2 编码器 ONNX 推理封装（供主控联调）。

    enc = FastEncoder(threads=8)
    common_np, individual_np = enc.encode(gop)     # 或模块级 encode(gop)

参数：
    gop  : numpy/torch，shape [1,4,3,256,256]，float32，已归一化到 [-?,?]（与训练口径一致）
返回：
    common_np     : np.ndarray float32 [1,1,120,8,8]   —— 编码器原始 common 特征（未量化）
    individual_np : np.ndarray float32 [1,4,144,4,4]   —— 编码器原始 individual 特征（未量化）

精度口径（见 encoder_precision.json）：
    ORT encoder.onnx 与 PyTorch codec.encode 在 4 个独立视频上前 3 GOP 的特征逐元素比对：
    common max_abs_diff <= ~9e-7，individual max_abs_diff <= ~3.3e-6；
    接 decoder.onnx 全 144 通道中性反量化解码后，重建 PSNR 偏差 <= ~2.1e-7 dB（<1e-4 dB 严格无损口径）。
    encoder.onnx：opset17，do_constant_folding=True，dynamo=False，静态 shape，
    用真实视频张量 tracing；导出期仅把 RelativePositionBias 的重复索引查表换成等价 F.embedding（onnx_patch.py），权重未改。

注意：
    - 本阶段只验证导出与精度，未测最终速度（速度留给主控阶段 B 独占测）。
    - 桌面原始目录只读；本模块不写桌面。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ONNX_PATH = HERE / "encoder.onnx"


class FastEncoder:
    def __init__(self, threads: int = 8):
        self.threads = int(threads)
        if not ONNX_PATH.exists():
            raise FileNotFoundError(f"encoder.onnx not found: {ONNX_PATH} (run export_encoder_onnx.py first)")
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = self.threads
        self._sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
        self._in_names = [i.name for i in self._sess.get_inputs()]

    def encode(self, gop):
        """输入 [1,4,3,256,256] gop，返回 (common_np, individual_np)，均为 float32 numpy。"""
        if hasattr(gop, "detach"):
            g = gop.detach().cpu().float().numpy()
        else:
            g = np.asarray(gop, dtype=np.float32)
        if tuple(g.shape) != (1, 4, 3, 256, 256):
            raise ValueError(f"gop must be [1,4,3,256,256], got {g.shape}")
        return tuple(self._sess.run(None, {"gop": np.ascontiguousarray(g)}))


_default = None


def get_default(threads: int = 8) -> FastEncoder:
    global _default
    if _default is None or _default.threads != threads:
        _default = FastEncoder(threads=threads)
    return _default


def encode(gop):
    """模块级快捷函数：用默认 ORT(threads=8) 引擎编码。"""
    return get_default(8).encode(gop)
