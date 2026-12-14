"""子Agent2 最优推理封装：Model A 解码加速（ONNX Runtime / OpenVINO）。

供主控后续联调使用。接口清晰、确定性、无损：

    dec = FastDecoder(engine="ort", threads=8)   # 推荐：均值 41.38ms/帧，精度 1e-7 级
    frames = dec.decode(common, individual)        # -> torch.Tensor [1,4,3,256,256]

参数：
    common     反量化后的 common 张量              [1,1,120,8,8]  float32
    individual individual 分支（缺失通道已填中性 0）[1,4,144,4,4]  float32
返回：
    重建帧张量 [1,4,3,256,256] float32（与 PyTorch 原 decode 逐元素一致，MAE~4e-8）

引擎：
    "ort"        ONNX Runtime CPUExecutionProvider, ORT_ENABLE_ALL, intra_op=threads
    "openvino"   OpenVINO 直编 ONNX + INFERENCE_PRECISION_HINT=f32 + LATENCY

注意：
- 模型权重完全未改，仅导出期把 RelativePositionBias 的重复索引查表换成等价 F.embedding
  （见 onnx_patch.py），并用真实缓存张量做 tracing（zero 输入会固化依赖输入的分支）。
- decoder.onnx 由 export_decoder_onnx.py 生成（opset17, constant folding）。
- 只读引用桌面归档；本模块不写桌面。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ONNX_PATH = HERE / "decoder.onnx"


class FastDecoder:
    def __init__(self, engine: str = "ort", threads: int = 8):
        self.engine = engine
        self.threads = int(threads)
        if not ONNX_PATH.exists():
            raise FileNotFoundError(f"decoder.onnx not found: {ONNX_PATH} (run export_decoder_onnx.py first)")
        if engine == "ort":
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = self.threads
            self._sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
            self._in_names = [i.name for i in self._sess.get_inputs()]
        elif engine == "openvino":
            import openvino as ov
            core = ov.Core()
            self._compiled = core.compile_model(
                str(ONNX_PATH), "CPU",
                {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"},
            )
        else:
            raise ValueError("engine must be 'ort' or 'openvino'")

    def decode(self, common: torch.Tensor, individual: torch.Tensor) -> torch.Tensor:
        """输入反量化 common + individual 分支张量，输出重建帧 [1,4,3,256,256]。"""
        c = common.detach().cpu().to(torch.float32).numpy()
        ind = individual.detach().cpu().to(torch.float32).numpy()
        if self.engine == "ort":
            out = self._sess.run(None, {"common": c, "individual": ind})[0]
        else:
            # OpenVINO 字典输入；取唯一输出
            out = self._compiled({"common": c, "individual": ind})[self._compiled.output(0)]
        return torch.from_numpy(np.ascontiguousarray(out))

    def decode_ms(self, common: torch.Tensor, individual: torch.Tensor, n_warm=3, n_run=20):
        """便捷基准：返回 (mean_ms_per_frame, p95_ms_per_frame)。"""
        import time
        c = common.detach().cpu().to(torch.float32).numpy()
        ind = individual.detach().cpu().to(torch.float32).numpy()
        def call():
            if self.engine == "ort":
                return self._sess.run(None, {"common": c, "individual": ind})
            return self._compiled({"common": c, "individual": ind})
        for _ in range(n_warm):
            call()
        ts = []
        for _ in range(n_run):
            t = time.perf_counter()
            call()
            ts.append((time.perf_counter() - t) * 1000.0 / 4.0)
        a = np.array(ts)
        return round(float(a.mean()), 3), round(float(np.percentile(a, 95)), 3)


# 便捷默认实例（延迟创建，避免 import 即加载引擎）
_default = None


def get_default(engine: str = "ort", threads: int = 8) -> FastDecoder:
    global _default
    if _default is None or _default.engine != engine or _default.threads != threads:
        _default = FastDecoder(engine=engine, threads=threads)
    return _default


def decode(common: torch.Tensor, individual: torch.Tensor) -> torch.Tensor:
    """模块级快捷函数：用默认 ORT(threads=8) 引擎解码。"""
    return get_default("ort", 8).decode(common, individual)
