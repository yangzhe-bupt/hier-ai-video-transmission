"""子Agent2：把 Model A 的 decode(common, individual) 导出为静态尺寸 ONNX。

- 只读引用 overnight_iter_20261210/scripts/common.py 的模型构建与缓存口径。
- 所有产物只写 opt_sprint_20261211/sub2_speed/。
- 输入：common [1,1,120,8,8]，individual [1,4,144,4,4]；输出：[1,4,3,256,256]。
- 固定 opset 17，do_constant_folding=True（若失败回退 opset 18）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE
SCRIPTS = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(SCRIPTS))
import common as C  # noqa: E402

SHAPE_C = (1, 1, 120, 8, 8)
SHAPE_I = (1, 4, 144, 4, 4)
BITS = 3


class DecodeWrap(torch.nn.Module):
    """完全对齐 adaptive/codec.py::decode 的推理路径，不动权重。"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, common, individual):
        temporal = self.m.temporal_decoder(common + self.m.individual_upsample(individual))
        frames = self.m.spatial_decoder(temporal.flatten(0, 1))
        return frames.reshape(1, 4, 3, 256, 256)


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    from onnx_patch import patch_relative_position_bias
    model = C.build_model()  # 触发 window_attention 模块加载
    patch_report = patch_relative_position_bias()  # 类级 patch，实例共享，导出走 F.embedding
    wrap = DecodeWrap(model).eval()
    # 关键：用真实缓存张量做 tracing。zero 输入会固化依赖输入值的分支（shift mask / reshape），
    # 导致导出图在真实输入下产生 0.04 级 MAE。静态尺寸不变，仅换 tracing 的样例值。
    entry = torch.load(C.BASE / "data/cache/reference_g0.pt", weights_only=False, map_location="cpu")
    cq = entry["cq"][3]
    icodes = entry["icodes"][3]
    c = cq
    ind = C.build_branch(icodes, list(range(icodes.shape[2])), icodes.shape[2], BITS)
    with torch.inference_mode():
        y = wrap(c, ind)
    if tuple(y.shape) != (1, 4, 3, 256, 256):
        raise RuntimeError(f"unexpected decode output shape: {y.shape}")
    print(f"[EXPORT] model built in {time.perf_counter()-t0:.1f}s; out={tuple(y.shape)}", flush=True)

    meta = dict(opset=None, status="pending", out_shape=list(y.shape),
                shape_common=list(SHAPE_C), shape_individual=list(SHAPE_I))
    for opset in (17, 18):
        try:
            t1 = time.perf_counter()
            # torch>=2.6 默认 dynamo exporter，对自定义 Swin3D 可能报错，强制 legacy。
            torch.onnx.export(
                wrap, (c, ind), str(OUT_DIR / "decoder.onnx"),
                input_names=["common", "individual"], output_names=["frames"],
                opset_version=opset, do_constant_folding=True, dynamo=False,
                dynamic_axes=None,
            )
            meta["opset"] = opset
            meta["status"] = "ok"
            meta["export_seconds"] = round(time.perf_counter() - t1, 2)
            meta["onnx_bytes"] = (OUT_DIR / "decoder.onnx").stat().st_size
            print(f"[EXPORT] ok opset={opset} bytes={meta['onnx_bytes']}", flush=True)
            break
        except TypeError as e:
            # 某些 torch 版本不接受 dynamo kwarg，去掉重试。
            if "dynamo" in str(e):
                t1 = time.perf_counter()
                torch.onnx.export(
                    wrap, (c, ind), str(OUT_DIR / "decoder.onnx"),
                    input_names=["common", "individual"], output_names=["frames"],
                    opset_version=opset, do_constant_folding=True,
                )
                meta.update(opset=opset, status="ok",
                            export_seconds=round(time.perf_counter() - t1, 2),
                            onnx_bytes=(OUT_DIR / "decoder.onnx").stat().st_size)
                print(f"[EXPORT] ok(no-dynamo) opset={opset}", flush=True)
                break
            meta["status"] = "failed"
            meta["error"] = str(e)[:500]
            raise
        except Exception as e:
            meta["status"] = "failed"
            meta["error"] = str(e)[:500]
            print(f"[EXPORT] opset={opset} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    (OUT_DIR / "export_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if meta["status"] != "ok":
        raise RuntimeError(f"ONNX export failed: {meta.get('error')}")


if __name__ == "__main__":
    main()
