"""阶段A 子Agent2：完全可逆（0.0000 dB 画质损失）的熵编码封装模块。

所有变换均为对 3bit 量化码（uint8 0..7）的双射变换 + 无损压缩：
  - 解压后量化码与原码逐位一致（bit-exact），不改动任何反量化/重建流程。
  - 这是码率优化，不是画质提升；LPIPS=NA，未伪造。
  - bits=4/5 未训练，本模块只用原生 3bit。

对外接口（主控 B2 联调）：
  compress_gop(codes_common, codes_ind, header_bytes, order, scheme=DEFAULT_SCHEME) -> bytes
  decompress_gop(blob) -> (codes_common, codes_ind, header_bytes, order)
    - codes_common : np.ndarray uint8, 形状 (1,1,120,8,8)，值 0..7
    - codes_ind    : np.ndarray uint8, 形状 (1,4,k,4,4)，值 0..7（k 个保留通道，已按 order 排序）
    - header_bytes : bytes，18B per_gop_energy 位图头（原样透传/参与压缩）
    - order        : list[int]，长度 k 的保留通道索引（已按能量降序）

关于线字节口径：report.json 的“真实线字节”= 压缩码流长度 + 18B 头（未并入压缩时）
或 = 压缩码流长度（并入压缩时，头已在流内）。本文件 blob 额外带自描述元数据
（magic/scheme/k/order/长度），供离线联调逐位往返；生产收发双方约定同一 scheme 后
可剥离该元数据，元数据不计入 report 的线字节。
"""
from __future__ import annotations

import struct
import zlib
from typing import Any

import numpy as np

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover
    zstd = None
import lzma

MAGIC = b"EV2\x00"
BITS = 3

# --------------------------- 无损变换 ---------------------------

def _pack3(codes: np.ndarray) -> bytes:
    a = np.asarray(codes, dtype=np.uint8).reshape(-1)
    if np.any(a >= (1 << BITS)):
        raise ValueError("code outside bit depth")
    binary = ((a[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)
    return np.packbits(binary).tobytes()


def _unpack3(payload: bytes, count: int) -> np.ndarray:
    b = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:count * BITS]
    return (b.reshape(count, BITS) * (1 << np.arange(BITS - 1, -1, -1))).sum(1).astype(np.uint8)


def _spatial_delta(arr: np.ndarray) -> np.ndarray:
    """common [1,1,C,8,8]：每行 8×8 内水平相邻像素 mod8 差分。d[...,0]=c[...,0]。"""
    x = np.asarray(arr, dtype=np.uint8)
    d = np.empty_like(x)
    d[..., 0] = x[..., 0]
    d[..., 1:] = (x[..., 1:] - x[..., :-1]) & 7
    return d


def _spatial_delta_inv(d: np.ndarray) -> np.ndarray:
    x = np.empty_like(d)
    x[..., 0] = d[..., 0]
    for j in range(1, d.shape[-1]):
        x[..., j] = (x[..., j - 1] + d[..., j]) & 7
    return x


def _temporal_delta(arr: np.ndarray) -> np.ndarray:
    """individual [1,4,k,4,4]：沿帧维 dim=1，d[0]=c[0], d[t]=(c[t]-c[t-1])%8。"""
    x = np.asarray(arr, dtype=np.uint8)
    d = np.empty_like(x)
    d[:, 0] = x[:, 0]
    d[:, 1:] = (x[:, 1:] - x[:, :-1]) & 7
    return d


def _temporal_delta_inv(d: np.ndarray) -> np.ndarray:
    x = np.empty_like(d)
    x[:, 0] = d[:, 0]
    for t in range(1, d.shape[1]):
        x[:, t] = (x[:, t - 1] + d[:, t]) & 7
    return x


# --------------------------- 无损压缩/解压 ---------------------------

def _codec_compress(data: bytes, codec: tuple[str, int]) -> bytes:
    kind, level = codec
    if kind == "zlib":
        return zlib.compress(data, level)
    if kind == "zstd":
        if zstd is None:
            raise RuntimeError("zstandard not installed")
        return zstd.ZstdCompressor(level=level).compress(data)
    if kind == "lzma":
        return lzma.compress(data, preset=level if level is not None else 6)
    raise ValueError(f"unknown codec {kind}")


def _codec_decompress(blob: bytes, codec: tuple[str, int]) -> bytes:
    kind, level = codec
    if kind == "zlib":
        return zlib.decompress(blob)
    if kind == "zstd":
        return zstd.ZstdDecompressor().decompress(blob)
    if kind == "lzma":
        return lzma.decompress(blob)
    raise ValueError(f"unknown codec {kind}")


# --------------------------- 方案注册表 ---------------------------
# common/ind 变换名；header_in_common=True 表示 18B 头并入 common 流一起压。
SCHEMES: dict[str, dict[str, Any]] = {
    "Baseline_Packed_Zlib":      dict(common="pack3", ind="pack3", codec=("zlib", 6), header_in_common=False),
    "ByteAligned_Zlib6":         dict(common="byte", ind="byte", codec=("zlib", 6), header_in_common=False),
    "ByteAligned_Zlib9":         dict(common="byte", ind="byte", codec=("zlib", 9), header_in_common=False),
    "ByteAligned_Zstd6":         dict(common="byte", ind="byte", codec=("zstd", 6), header_in_common=False),
    "ByteAligned_Zstd12":        dict(common="byte", ind="byte", codec=("zstd", 12), header_in_common=False),
    "TemporalDelta_U8_Zlib":     dict(common="byte", ind="tdelta_u8", codec=("zlib", 6), header_in_common=False),
    "TemporalDelta_CF_Zlib":     dict(common="byte", ind="tdelta_cf", codec=("zlib", 6), header_in_common=False),
    "TemporalDelta_U8_Zstd":     dict(common="byte", ind="tdelta_u8", codec=("zstd", 6), header_in_common=False),
    "TemporalDelta_CF_Zstd":     dict(common="byte", ind="tdelta_cf", codec=("zstd", 6), header_in_common=False),
    "TemporalDelta_U8_Lzma":     dict(common="byte", ind="tdelta_u8", codec=("lzma", 6), header_in_common=False),
    "TemporalDelta_CF_Lzma":     dict(common="byte", ind="tdelta_cf", codec=("lzma", 6), header_in_common=False),
    "SpatialDelta_Zlib":         dict(common="spatial", ind="byte", codec=("zlib", 6), header_in_common=False),
    "SpatialDelta_Zstd":         dict(common="spatial", ind="byte", codec=("zstd", 6), header_in_common=False),
    "HeaderIncluded_Zlib":       dict(common="pack3", ind="pack3", codec=("zlib", 6), header_in_common=True),
    "HeaderIncluded_TD_CF_Zlib": dict(common="byte", ind="tdelta_cf", codec=("zlib", 6), header_in_common=True),
}
DEFAULT_SCHEME = "TemporalDelta_U8_Zstd"  # 全量筛选的最优过门槛方案（见 report.json）


def _serialize(codes: np.ndarray, transform: str) -> bytes:
    x = np.asarray(codes, dtype=np.uint8)
    if transform == "pack3":
        return _pack3(x)
    if transform == "byte":
        return x.tobytes()
    if transform == "spatial":
        return _spatial_delta(x).tobytes()
    if transform == "tdelta_u8":
        return _temporal_delta(x).tobytes()
    if transform == "tdelta_cf":
        x4 = x.reshape(1, 4, x.shape[2], 4, 4)          # (1,4,k,4,4)
        d = _temporal_delta(x4)                         # (1,4,k,4,4)
        cf = d.transpose(0, 2, 1, 3, 4)                 # (1,k,4,4,4)
        return cf.tobytes()
    raise ValueError(f"unknown transform {transform}")


def _deserialize(payload: bytes, transform: str, shape: tuple[int, ...]) -> np.ndarray:
    if transform == "pack3":
        return _unpack3(payload, int(np.prod(shape))).reshape(shape)
    if transform == "byte":
        return np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy()
    if transform == "spatial":
        return _spatial_delta_inv(np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy())
    if transform == "tdelta_u8":
        s4 = (1, 4, shape[2], 4, 4)
        return _temporal_delta_inv(np.frombuffer(payload, dtype=np.uint8).reshape(s4).copy())
    if transform == "tdelta_cf":
        k = shape[2]
        cf = np.frombuffer(payload, dtype=np.uint8).reshape(1, k, 4, 4, 4)
        d = cf.transpose(0, 2, 1, 3, 4)                 # (1,4,k,4,4)
        return _temporal_delta_inv(d.copy())
    raise ValueError(f"unknown transform {transform}")


def compress_codes(codes_common: np.ndarray, codes_ind: np.ndarray,
                   header_bytes: bytes | None, scheme: str):
    """返回 (wire_cost, c_stream, i_stream)。wire_cost=report 口径线字节。"""
    cfg = SCHEMES[scheme]
    cbuf = _serialize(codes_common, cfg["common"])
    if cfg["header_in_common"]:
        h = header_bytes if header_bytes is not None else b""
        cbuf = bytes([len(h)]) + h + cbuf
    c_stream = _codec_compress(cbuf, cfg["codec"])
    if codes_ind.size == 0:
        i_stream = b""  # A 档 k=0：无个体码，不计字节（与上一轮基线口径一致）
    else:
        ibuf = _serialize(codes_ind, cfg["ind"])
        i_stream = _codec_compress(ibuf, cfg["codec"])
    wire_cost = len(c_stream) + len(i_stream) + (0 if cfg["header_in_common"] else len(header_bytes or b""))
    return wire_cost, c_stream, i_stream


def decompress_codes(c_stream: bytes, i_stream: bytes, common_shape: tuple[int, ...],
                     ind_shape: tuple[int, ...], scheme: str):
    cfg = SCHEMES[scheme]
    cbuf = _codec_decompress(c_stream, cfg["codec"])
    header_bytes = None
    if cfg["header_in_common"]:
        hlen = cbuf[0]
        header_bytes = cbuf[1:1 + hlen]
        cbuf = cbuf[1 + hlen:]
    codes_common = _deserialize(cbuf, cfg["common"], common_shape)
    if ind_shape[2] == 0:
        codes_ind = np.zeros(ind_shape, dtype=np.uint8)
    else:
        ibuf = _codec_decompress(i_stream, cfg["codec"])
        codes_ind = _deserialize(ibuf, cfg["ind"], ind_shape)
    return codes_common, codes_ind, header_bytes


# --------------------------- 对外封装 API ---------------------------

_SCHEME_ID = {name: i for i, name in enumerate(SCHEMES)}
_ID_SCHEME = {i: name for name, i in _SCHEME_ID.items()}


def compress_gop(codes_common, codes_ind, header_bytes, order, scheme: str = DEFAULT_SCHEME) -> bytes:
    """压缩一个 GOP 的量化码 + 18B 头 + order。返回自描述 blob（可无损往返）。

    codes_common : np.ndarray uint8 (1,1,120,8,8)
    codes_ind    : np.ndarray uint8 (1,4,k,4,4)
    header_bytes : bytes（18B 位图头）
    order        : list[int]（长度 k 的保留通道索引）
    """
    cc = np.asarray(codes_common, dtype=np.uint8)
    ci = np.asarray(codes_ind, dtype=np.uint8)
    k = ci.shape[2]
    sid = _SCHEME_ID[scheme]
    _, c_stream, i_stream = compress_codes(cc, ci, header_bytes, scheme)
    order_b = bytes(int(x) & 0xFF for x in order)
    return b"".join([
        MAGIC,
        struct.pack("<BHH", sid, k, len(order_b)),
        bytes([len(header_bytes or b"")]),
        header_bytes or b"",
        order_b,
        struct.pack("<II", len(c_stream), len(i_stream)),
        c_stream, i_stream,
    ])


def decompress_gop(blob: bytes):
    """-> (codes_common, codes_ind, header_bytes, order)，与 compress_gop 输入逐位一致。"""
    assert blob[:4] == MAGIC, "bad magic"
    sid, k, olen = struct.unpack("<BHH", blob[4:9])
    scheme = _ID_SCHEME[sid]
    hlen = blob[9]
    header_bytes = blob[10:10 + hlen]
    pos = 10 + hlen
    order = list(blob[pos:pos + olen]); pos += olen
    clen, ilen = struct.unpack("<II", blob[pos:pos + 8]); pos += 8
    c_stream = blob[pos:pos + clen]; pos += clen
    i_stream = blob[pos:pos + ilen]
    common_shape = (1, 1, 120, 8, 8)
    ind_shape = (1, 4, k, 4, 4)
    codes_common, codes_ind, hdr2 = decompress_codes(
        c_stream, i_stream, common_shape, ind_shape, scheme)
    if hdr2 is not None:
        header_bytes = hdr2
    return codes_common, codes_ind, header_bytes, order


if __name__ == "__main__":
    # 单元自检：对每套方案做随机 3bit 码的逐位往返 + 公开 API 往返。
    rng = np.random.default_rng(0)
    cc = rng.integers(0, 8, size=(1, 1, 120, 8, 8), dtype=np.uint8)
    ci = rng.integers(0, 8, size=(1, 4, 144, 4, 4), dtype=np.uint8)
    hdr = bytes(rng.integers(0, 256, size=18, dtype=np.uint8))
    order = list(range(144))
    for name in SCHEMES:
        wire, cs, ix = compress_codes(cc, ci, hdr, name)
        rc, ri, rh = decompress_codes(cs, ix, cc.shape, ci.shape, name)
        assert np.array_equal(cc, rc) and np.array_equal(ci, ri), f"FAIL {name}"
        blob = compress_gop(cc, ci, hdr, order, name)
        bcc, bci, bh, bo = decompress_gop(blob)
        assert np.array_equal(cc, bcc) and np.array_equal(ci, bci) and bh == hdr and bo == order
        print(f"{name:28s} wire={wire:6d}B  bit_exact=True")
    print("ALL SCHEMES BIT-EXACT OK")
