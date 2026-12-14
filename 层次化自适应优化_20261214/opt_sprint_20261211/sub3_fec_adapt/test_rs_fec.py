"""RS(4,4+m) 单元测试：穷举验证任意丢 m 片 100% 比特无损恢复。

覆盖 m ∈ {0,1,2,3,4}，每个 m 穷举 C(4+m, m) 种丢失组合，
对 zfec / reedsolo / 纯 Python GF(256) 三后端逐一比对原始 2880B 字节流。
运行：python test_rs_fec.py [--quick]
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_fec as R  # noqa: E402


def make_data() -> bytes:
    """确定性伪随机 2880B（不是网络 seed，仅用于码字测试）。"""
    x = 0x12345678
    out = bytearray()
    for _ in range(R.COMMON_BYTES):
        x = (1103515245 * x + 12345) & 0xFFFFFFFF
        out.append((x >> 16) & 0xFF)
    return bytes(out)


def test_split_shapes(verbose=False):
    data = make_data()
    shards = R.split_data(data)
    assert len(shards) == 4, "必须切成 4 片"
    assert all(len(s) == 720 for s in shards), "每片必须 720B"
    assert b"".join(shards) == data, "分片拼接必须无损"
    if verbose:
        print("[OK] split: 2880B -> 4 x 720B")


def test_systematic(backend):
    data = make_data()
    shares = R.rs_encode(data, 4, backend=backend)
    assert len(shares) == 8
    assert b"".join(shares[:4]) == data, "systematic 前 4 片必须等于原始数据"
    if R.rs_decode({i: shares[i] for i in range(4)}, total=8, backend=backend) != data:
        raise AssertionError("无丢包路径失败")
    return True


def test_exhaustive_m(backend, m):
    data = make_data()
    shares = R.rs_encode(data, m, backend=backend)
    total = 4 + m
    assert len(shares) == total
    cases = list(itertools.combinations(range(total), m)) if m > 0 else [()]
    ok = 0
    for drop in cases:
        got = {i: shares[i] for i in range(total) if i not in drop}
        rec = R.rs_decode(got, total=total, backend=backend)
        if rec != data:
            raise AssertionError(f"{backend} m={m} drop={drop} 恢复失败")
        ok += 1
    return ok


def test_beyond_capability(backend):
    """丢 m+1 片必须无法恢复（返回 None 或不等），证明 m 是真实能力边界。"""
    data = make_data()
    m = 2
    shares = R.rs_encode(data, m, backend=backend)
    got = {i: shares[i] for i in range(2)}  # 只保留 2 片 < k=4
    assert R.rs_decode(got, total=6, backend=backend) is None, "少于 k 片必须拒绝解码"
    return True


def main():
    t0 = time.time()
    quick = "--quick" in sys.argv
    report = dict(test="rs_fec_exhaustive", backend_default=R.get_backend(),
                  available=R.available_backends(), split={}, systematic={},
                  exhaustive={}, beyond_capability={}, all_pass=True, errors=[])
    test_split_shapes(verbose=True)
    report["split"] = dict(shards=4, shard_bytes=720, total_bytes=2880, pass_=True)

    backends = [R.get_backend()] if quick else R.available_backends()
    for b in backends:
        try:
            report["systematic"][b] = test_systematic(b)
            per_m = {}
            for m in (0, 1, 2, 3, 4):
                n = test_exhaustive_m(b, m)
                per_m[str(m)] = dict(cases=n, expected=(1 if m == 0 else
                                     len(list(itertools.combinations(range(4 + m), m)))), pass_=True)
                print(f"[OK] {b:11} m={m} 丢 {m} 片: {n}/{n} 组合比特无损", flush=True)
            report["exhaustive"][b] = per_m
            report["beyond_capability"][b] = test_beyond_capability(b)
        except Exception as e:
            report["all_pass"] = False
            report["errors"].append(f"{b}: {e!r}")
            print(f"[FAIL] {b}: {e!r}", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 2)
    out = HERE / "rs_unit_test.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[RESULT] all_pass={report['all_pass']} elapsed={report['elapsed_s']}s -> {out}", flush=True)
    if not report["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
