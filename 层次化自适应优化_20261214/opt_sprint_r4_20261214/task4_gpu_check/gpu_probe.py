# -*- coding: utf-8 -*-
"""任务4-步骤1：nvidia-smi 硬件探测 -> gpu_hardware.json（纯只读，无安装）。"""
from __future__ import annotations
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception as ex:
        out = ""
        print("nvidia-smi failed:", ex)
    d = dict(created_at="2026-12-14", raw_head=out[:1200])
    m = re.search(r"NVIDIA-SMI\s+([\d.]+)\s+Driver Version:\s+([\d.]+)\s+CUDA Version:\s+([\d.]+)", out)
    if m:
        d["nvidia_smi_version"] = m.group(1)
        d["driver"] = m.group(2)
        d["cuda_version"] = m.group(3)     # 驱动支持的最高 CUDA
    g = re.search(r"NVIDIA GeForce RTX\s+(\d{4})[^|]*\|\s*\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+([\d]+)MiB", out)
    d["name"] = "NVIDIA GeForce RTX 5070" if "RTX 5070" in out else (
        ("NVIDIA GeForce RTX " + g.group(1)) if g else "unknown")
    mem = re.search(r"([\d]+)MiB\s*/\s*([\d]+)MiB", out)
    d["memory_mb"] = int(mem.group(2)) if mem else (int(g.group(2)) if g else None)
    d["arch_expected"] = "Blackwell sm_120 (RTX 5070)"
    d["pytorch_wheel_needed"] = "cu128 (CUDA 12.8) or newer"
    (HERE / "gpu_hardware.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[GPU-HW] name={d['name']} mem={d['memory_mb']} driver={d.get('driver')} "
          f"cuda_max={d.get('cuda_version')}")


if __name__ == "__main__":
    main()
