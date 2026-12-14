# -*- coding: utf-8 -*-
"""任务4-步骤2：独立 .venv-gpu 搭建（严禁修改 .venv-ping-lan）。

严格超时：安装总计时 > 15 分钟（900s）或网络报错立即停止，记录 gpu_setup_status.json，
不重试死循环，直接返回（失败不阻塞阶段一/三）。

用法：python setup_gpu_env.py
"""
from __future__ import annotations
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE.parent.parent / ".venv-gpu"
PY = VENV / "Scripts" / "python.exe"
TIMEOUT_S = 900
STATUS = dict(created_at="2026-12-14", venv=str(VENV),
              strategy="create independent .venv-gpu; NEVER touch .venv-ping-lan",
              steps=[], status="PENDING")


def save(status, detail=""):
    STATUS["status"] = status
    if detail:
        STATUS["detail"] = detail
    (HERE / "gpu_setup_status.json").write_text(
        json.dumps(STATUS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[GPU-SETUP] {status}: {detail}", flush=True)


def run(cmd, timeout):
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        tail = (r.stdout + r.stderr)[-800:]
        STATUS["steps"].append(dict(cmd=" ".join(cmd[:6]), rc=r.returncode,
                                    sec=round(time.perf_counter() - t0, 1), tail=tail))
        return r.returncode == 0, tail
    except subprocess.TimeoutExpired:
        STATUS["steps"].append(dict(cmd=" ".join(cmd[:6]), rc="timeout",
                                    sec=round(time.perf_counter() - t0, 1)))
        return False, "TIMEOUT"
    except Exception as ex:
        STATUS["steps"].append(dict(cmd=" ".join(cmd[:6]), rc="error", detail=str(ex)[:200]))
        return False, str(ex)


def main():
    t_start = time.perf_counter()
    def remain():
        return TIMEOUT_S - (time.perf_counter() - t_start)

    if not PY.exists():
        save("CREATING", "creating .venv-gpu")
        ok, _ = run([sys.executable, "-m", "venv", str(VENV)], timeout=min(120, max(10, remain())))
        if not ok:
            save("FAILED", "venv creation failed")
            return
    save("VENV_READY", str(PY))

    # PyTorch CUDA 12.8 wheel（RTX 5070 sm_120 需 cu128+）
    if remain() < 60:
        save("TIMEOUT_SKIP_INSTALL", f"remaining={remain():.0f}s")
        return
    save("INSTALLING_TORCH", "pip install torch cu128 (timeout guard 900s)")
    ok, tail = run([str(PY), "-m", "pip", "install", "--index-url",
                    "https://download.pytorch.org/whl/cu128", "torch", "torchvision"],
                   timeout=max(10, int(remain())))
    if not ok:
        save("FAILED_INSTALL_TORCH", f"torch cu128 install failed: {tail[-300:]}")
        return
    if remain() < 30:
        save("TIMEOUT_AFTER_TORCH", "torch installed; skip lpips/ort-gpu")
        return

    for pkg in ("lpips", "onnxruntime-gpu"):
        ok, tail = run([str(PY), "-m", "pip", "install", pkg], timeout=max(10, int(remain())))
        STATUS["steps"].append(dict(pkg=pkg, ok=ok))
        if not ok:
            # lpips/ort-gpu 失败不致命，继续
            STATUS.setdefault("nonfatal_failures", []).append(pkg)

    # 验证 CUDA
    ok, tail = run([str(PY), "-c",
                    "import torch;print('CUDA',torch.cuda.is_available());"
                    "print('DEV',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"],
                   timeout=60)
    STATUS["cuda_available"] = "CUDA True" in tail
    STATUS["verify_tail"] = tail[-400:]
    STATUS["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    save("READY" if STATUS["cuda_available"] else "CUDA_UNAVAILABLE",
         f"elapsed={STATUS['elapsed_s']}s cuda={STATUS['cuda_available']}")


if __name__ == "__main__":
    main()
