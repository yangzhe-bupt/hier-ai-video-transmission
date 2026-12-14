# -*- coding: utf-8 -*-
"""任务3：4/5/6-bit（含 3-bit）统一无损压缩模块 entropy_v3_multibit。

算法（对 4 帧 GOP 的量化码张量）：
  1) 帧间差分：第 0 帧保留，第 1~3 帧 = 当前 - 前一帧（逐元素，有符号 int16）；
  2) ZigZag 映射：z = (d << 1) ^ (d >> 31) 的等价值（对 int16 用 (d<<1) ^ (d>>15)），
     即 0->0, -1->1, 1->2, -2->3, 2->4...，把有符号差分集中到 0 附近的小无符号值；
  3) zstandard(level=6) 压缩字节流。

接口（对 common 与 individual 两分支分别处理，兼容 best_entropy_v2 的调用习惯）：
  compress_codes(codes_common, codes_ind, header_bytes, scheme) -> (wire_cost, c_stream, i_stream)
  compress_gop(codes_common, codes_ind, header_bytes, order, scheme) -> bytes
  decompress_gop(blob) -> (codes_common, codes_ind, header_bytes, order)
  encode_stream(codes, bits) -> bytes      单分支无损压缩
  decode_stream(blob, shape, bits) -> ndarray

强制 100% 比特无损：解压后逐元素与输入量化码完全相等，否则 assert 失败。
支持 bits ∈ {3,4,5,6}；量化码取值 0..(2^bits-1)，用 uint8 存储。
"""
from __future__ import annotations
import struct
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
OVN = ROOT / "overnight_iter_20261210"
S1 = ROOT / "opt_sprint_20261211"
S2 = ROOT / "opt_sprint_r2_20261211"
for _p in [str(OVN / "scripts"), str(S1 / "sub3_fec_adapt"), str(S2 / "sub2_entropy_v2")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_SCHEME = "TemporalZigZag_U8_Zstd"
SCHEMES = (DEFAULT_SCHEME,)
_C = zstd.ZstdCompressor(level=6)
_D = zstd.ZstdDecompressor()


def zigzag_encode(d: np.ndarray) -> np.ndarray:
    """有符号 int16 差分 -> 无符号 uint16 zigzag（向量化）。"""
    d = d.astype(np.int32)
    return ((d << 1) ^ (d >> 31)).astype(np.uint16)


def zigzag_decode(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.int32)
    return ((z >> 1) ^ (-(z & 1))).astype(np.int16)


def encode_stream(codes: np.ndarray, bits: int) -> bytes:
    """单分支量化码 [T,C,H,W] (uint8) -> 无损压缩字节流。
    流头：magic(2) + bits(1) + ndim(1) + shape(5×uint16) = 14B，后接 zstd(zigzag 差分)。
    支持 2~5 维（真实量化码 common=[1,1,120,8,8] / individual=[1,4,144,4,4]）。"""
    assert bits in (3, 4, 5, 6), bits
    a = np.asarray(codes, dtype=np.uint8)
    assert 2 <= a.ndim <= 5, a.shape
    # 帧间差分：第 0 帧原样，其余帧与前一帧作差（有符号）
    diff = np.empty_like(a, dtype=np.int16)
    diff[0] = a[0].astype(np.int16)
    for t in range(1, a.shape[0]):
        diff[t] = a[t].astype(np.int16) - a[t - 1].astype(np.int16)
    zz = zigzag_encode(diff)                       # uint16
    raw = zz.astype(np.uint16).tobytes()
    blob = _C.compress(raw)
    shapes = list(a.shape) + [0] * (5 - a.ndim)     # 固定 5 个 uint16 槽
    head = b"VZ" + struct.pack("<BB5H", bits, a.ndim, *[x & 0xFFFF for x in shapes])
    return head + blob


def decode_stream(blob: bytes) -> np.ndarray:
    magic = blob[:2]
    assert magic == b"VZ", f"bad magic {magic!r}"
    bits, ndim, d0, d1, d2, d3, d4 = struct.unpack("<BB5H", blob[2:14])
    assert bits in (3, 4, 5, 6) and 2 <= ndim <= 5, (bits, ndim)
    shape = tuple([d0, d1, d2, d3, d4][:ndim])
    raw = _D.decompress(blob[14:])
    zz = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    diff = zigzag_decode(zz)
    a = np.empty(shape, dtype=np.uint8)
    a[0] = diff[0].astype(np.uint8)
    for t in range(1, shape[0]):
        a[t] = (a[t - 1].astype(np.int16) + diff[t]).astype(np.uint8)
    return a


def compress_codes(codes_common: np.ndarray, codes_ind: np.ndarray,
                   header_bytes: bytes, scheme: str = DEFAULT_SCHEME, bits: int = 3):
    """兼容 best_entropy_v2 签名；返回 (wire_cost, c_stream, i_stream)。
    wire_cost = 两流真实字节 + 头字节（不含 pad）。"""
    assert scheme in SCHEMES, scheme
    cs = encode_stream(codes_common, bits)
    ix = encode_stream(codes_ind, bits)
    return len(cs) + len(ix) + len(header_bytes), cs, ix


def compress_gop(codes_common, codes_ind, header_bytes, order, scheme=DEFAULT_SCHEME, bits=3):
    wc, cs, ix = compress_codes(codes_common, codes_ind, header_bytes, scheme, bits)
    # 单 blob：magic + c_len(4) + i_len(4) + header + cs + ix
    head_len = len(header_bytes)
    return b"VG" + struct.pack("<IIH", len(cs), len(ix), head_len) + header_bytes + cs + ix


def decompress_gop(blob: bytes):
    assert blob[:2] == b"VG", f"bad magic {blob[:2]!r}"
    c_len, i_len, head_len = struct.unpack("<IIH", blob[2:12])
    header = blob[12:12 + head_len]
    cs = blob[12 + head_len:12 + head_len + c_len]
    ix = blob[12 + head_len + c_len:12 + head_len + c_len + i_len]
    return decode_stream(cs), decode_stream(ix), header


def self_test():
    """自检：3/4/5/6-bit 随机码 + 真实量化码形状，100% 比特无损。"""
    rng = np.random.default_rng(910101)
    for bits in (3, 4, 5, 6):
        L = (1 << bits) - 1
        a = rng.integers(0, L + 1, size=(4, 1, 120, 8, 8), dtype=np.uint8)
        b = rng.integers(0, L + 1, size=(4, 4, 144, 4, 4), dtype=np.uint8)
        da, db = decode_stream(encode_stream(a, bits)), decode_stream(encode_stream(b, bits))
        assert np.array_equal(a, da) and np.array_equal(b, db), f"lossless fail bits={bits}"
    return True


if __name__ == "__main__":
    print("self_test:", self_test())
