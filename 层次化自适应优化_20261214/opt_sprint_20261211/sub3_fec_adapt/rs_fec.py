"""RS(4, 4+m) 纠删码：common 基础层 2880B 均分 k=4 片（每片 720B）。

后端优先级：zfec 1.6.0.0 > reedsolo 1.7.0 > 纯 Python GF(256) 范德蒙。
不变量（由 test_rs_fec.py 穷举验证）：
  - 任意丢失 <= m 片（数据片或校验片任意组合）均可 100% 比特无损恢复原始 2880B。
  - 数据片原样保留（systematic code），无丢包时零解码开销。
  - 支持动态 m ∈ {0,1,2,3,4}；m=0 退化为纯 4 片无冗余。

只读依赖：无。不写桌面目录。
"""
from __future__ import annotations

import itertools

K_DATA = 4
COMMON_BYTES = 2880
SHARD_BYTES = COMMON_BYTES // K_DATA  # 720


# ---------------------------------------------------------------------------
# 纯 Python GF(256) 范德蒙 RS（最后兜底，无第三方依赖）
# ---------------------------------------------------------------------------
def _gf_mul(a: int, x: int) -> int:
    """GF(256) 乘法，本原多项式 x^8+x^4+x^3+x^2+1 (0x11D)。"""
    r = 0
    for _ in range(8):
        if x & 1:
            r ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1D
        x >>= 1
    return r


def _gf_pow(a: int, n: int) -> int:
    r = 1
    for _ in range(n):
        r = _gf_mul(r, a)
    return r


def _gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("GF(256) inverse of 0")
    for x in range(1, 256):
        if _gf_mul(a, x) == 1:
            return x
    raise RuntimeError("no inverse")


def _vandermonde_matrix(k: int, total: int):
    """行 = 共享点编号 0..total-1，列 = 幂次 0..k-1；前 k 行为单位阵（systematic）。"""
    rows = []
    for i in range(k):
        rows.append([1 if j == i else 0 for j in range(k)])
    for i in range(k, total):
        x = i + 1  # parity 评估点取 1,2,3,4（与 data 的 0 点不同）
        rows.append([_gf_pow(x, j) for j in range(k)])
    return rows


def _mat_inv_gf(mat):
    n = len(mat)
    a = [list(row) + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        piv = next((r for r in range(col, n) if a[r][col] != 0), None)
        if piv is None:
            raise ValueError("singular matrix")
        a[col], a[piv] = a[piv], a[col]
        inv = _gf_inv(a[col][col])
        a[col] = [_gf_mul(v, inv) for v in a[col]]
        for r in range(n):
            if r != col and a[r][col]:
                f = a[r][col]
                a[r] = [x ^ _gf_mul(f, y) for x, y in zip(a[r], a[col])]
    return [row[n:] for row in a]


def _pure_encode(blocks, k, total):
    rows = _vandermonde_matrix(k, total)[k:]
    out = list(blocks)
    n = len(blocks[0])
    for row in rows:
        share = bytearray(n)
        for j in range(k):
            c = row[j]
            if c == 1:
                for i in range(n):
                    share[i] ^= blocks[j][i]
            elif c:
                for i in range(n):
                    share[i] ^= _gf_mul(c, blocks[j][i])
        out.append(bytes(share))
    return out


def _pure_decode(blocks, blocknums, k, total):
    rows = _vandermonde_matrix(k, total)
    sub = [rows[i] for i in blocknums]
    inv = _mat_inv_gf(sub)
    n = len(blocks[0])
    out = []
    for j in range(k):
        res = bytearray(n)
        for r in range(k):
            c = inv[j][r]
            if c == 1:
                for i in range(n):
                    res[i] ^= blocks[r][i]
            elif c:
                for i in range(n):
                    res[i] ^= _gf_mul(c, blocks[r][i])
        out.append(bytes(res))
    return out


# ---------------------------------------------------------------------------
# 后端探测
# ---------------------------------------------------------------------------
def available_backends() -> list[str]:
    out = []
    try:
        from zfec import Encoder, Decoder  # noqa: F401
        out.append("zfec")
    except Exception:
        pass
    try:
        from reedsolo import RSCodec  # noqa: F401
        out.append("reedsolo")
    except Exception:
        pass
    out.append("pure_gf256")
    return out


_BACKEND = None


def set_backend(name: str):
    global _BACKEND
    if name not in available_backends():
        raise ValueError(f"backend unavailable: {name}")
    _BACKEND = name
    return name


def get_backend() -> str:
    global _BACKEND
    if _BACKEND is None:
        backends = available_backends()
        _BACKEND = "zfec" if "zfec" in backends else (
            "reedsolo" if "reedsolo" in backends else "pure_gf256")
    return _BACKEND


# ---------------------------------------------------------------------------
# 统一 API
# ---------------------------------------------------------------------------
def split_data(data: bytes, k: int = K_DATA, shard_bytes: int | None = None):
    """把 data 切成 k 个等长片；必须整除。"""
    if shard_bytes is None:
        if len(data) % k:
            raise ValueError(f"data length {len(data)} not divisible by k={k}")
        shard_bytes = len(data) // k
    if shard_bytes * k != len(data):
        raise ValueError("shard_bytes * k != len(data)")
    return tuple(data[i * shard_bytes:(i + 1) * shard_bytes] for i in range(k))


def rs_encode(data: bytes, m: int, k: int = K_DATA, backend: str | None = None):
    """返回 k+m 个 share（bytes）；前 k 个为原始分片（systematic）。m 可为 0。"""
    if m not in (0, 1, 2, 3, 4):
        raise ValueError("m must be in {0,1,2,3,4}")
    blocks = split_data(data, k)
    total = k + m
    if m == 0:
        return list(blocks)
    b = backend or get_backend()
    if b == "zfec":
        from zfec import Encoder
        return list(Encoder(k, total).encode(blocks))
    if b == "reedsolo":
        # 逐字节位置构成一个 RS(k, k+m) 码字：k 个数据符号来自 k 个分片，
        # m 个 ecc 符号组成 m 个 parity share 的对应字节。
        from reedsolo import RSCodec
        codec = RSCodec(m)
        n = len(blocks[0])
        out = list(blocks)
        for j in range(m):
            share = bytearray(n)
            for i in range(n):
                col = bytes(blocks[t][i] for t in range(k))
                share[i] = codec.encode(col)[k + j]
            out.append(bytes(share))
        return out
    return _pure_encode(blocks, k, total)


def rs_decode(shares: dict[int, bytes], k: int = K_DATA, total: int | None = None,
              backend: str | None = None) -> bytes | None:
    """shares: {share_index: bytes}；任意 >=k 个 share 可恢复，返回原始 data。"""
    if len(shares) < k:
        return None
    idx_all = sorted(shares)
    if total is None:
        total = max(idx_all) + 1
    idx = idx_all[:k]
    blocks = [shares[i] for i in idx]
    n = len(blocks[0])
    if any(len(b) != n for b in blocks):
        return None
    if set(idx) == set(range(k)):
        return b"".join(blocks)
    b = backend or get_backend()
    if b == "zfec":
        from zfec import Decoder
        dec = Decoder(k, total)
        rec = dec.decode(tuple(blocks), tuple(idx))
        return b"".join(rec)
    if b == "reedsolo":
        from reedsolo import RSCodec
        codec = RSCodec(total - k)
        # 每个字节位置 i 构成一个 RS 码字：k 个数据符号 + (total-k) 个 ecc 符号。
        # 恢复出 k 个数据符号 => 每个数据分片各 1 字节。
        out = [bytearray(n) for _ in range(k)]
        for i in range(n):
            col = bytearray(total)
            for si, s in shares.items():
                col[si] = s[i]
            # 所有缺失位置（数据片与校验片）都必须声明为 erasure，
            # 否则未收到的校验片填 0 会被当成"错误值"，4 个 ecc 无法同时纠 3 erasure + 1 error。
            erase_pos = [j for j in range(total) if j not in shares]
            try:
                dec = codec.decode(bytes(col), erase_pos=erase_pos)
            except Exception:
                return None
            msg = dec[0] if isinstance(dec, tuple) else dec
            symbols = bytes(msg)[:k]
            for j in range(k):
                out[j][i] = symbols[j]
        return b"".join(bytes(x) for x in out)
    rec = _pure_decode(blocks, idx, k, total)
    return b"".join(rec)


def liveness_check() -> dict:
    """三后端一致性烟雾自检（穷举丢 m 片在 test_rs_fec.py）。"""
    data = bytes((i * 37 + 11) & 0xFF for i in range(COMMON_BYTES))
    out = {}
    for b in available_backends():
        ok = True
        try:
            shares = rs_encode(data, 4, backend=b)
            for drop in itertools.combinations(range(8), 4):
                got = {i: shares[i] for i in range(8) if i not in drop}
                if rs_decode(got, total=8, backend=b) != data:
                    ok = False
                    break
        except Exception as e:  # pragma: no cover
            ok = False
            out[b + "_err"] = repr(e)
        out[b] = ok
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(dict(backend=get_backend(), available=available_backends(),
                          liveness=liveness_check()), ensure_ascii=False, indent=2))
