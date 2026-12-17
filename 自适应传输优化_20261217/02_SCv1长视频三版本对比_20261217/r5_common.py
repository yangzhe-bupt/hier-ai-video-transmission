# -*- coding: utf-8 -*-
"""第五轮 SCV1 长视频三版本横向对比公共模块。

铁律：仅 SCV1 权重(4b5e4a34)；21 槽等预算 spread=0；缺失增强组在反量化特征空间严格置0
（groups 截断，绝不填中性码32）；冻帧 decodable=False；psnr_all 逐帧按实际渲染画面；
视频源排除 check.mp4；工程直白语言禁比喻。所有产物写 r5 目录，桌面只读。
"""
from __future__ import annotations
import json, math, socket, struct, sys, threading, time, hashlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT / "_github_upload_tmp" / "论文复现" / "模型交接" / "SCV1_1Mbps_20261212"
CKPT = REPO / "weights" / "scv1_common16_6bit_epoch15.pt"
CKPT_SHA_PREFIX = "4b5e4a34"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from scalable.runtime import configure
configure()
from scalable.model import load_model
from scalable.packets import codes, packetize, receive, HEADER, IP_UDP_BYTES, SHAPES
import rs_fec

GROUPS = 5            # 基础+5组 = 目标档
BASE_N = 6            # 基础层包数
TOTAL_SLOTS = 21      # 21 槽等预算
RS_MAGIC = b'RS01'
RS_HEADER = struct.Struct('!4sIIH')  # magic, gop, idx, crc16

# 反馈包 payload（15B / wire 43B）。本轮 21 槽 > 16 位，故 3 个 GOP 位图各用 uint32，
# gop_idx 用 uint16（180 GOP < 65536）+ decodable uint8：2+4+4+4+1=15B。
FB_FMT = "<HIIIB"
FB_PAYLOAD_LEN = struct.calcsize(FB_FMT)   # 15
FB_WIRE = FB_PAYLOAD_LEN + IP_UDP_BYTES     # 43
FB_BITMAP_BITS = 21

# 30 秒 / 180 GOP / 720 帧，五阶段
N_GOP = 180
N_FRAME = 720
FPS = 24
FRAME_MS = 1000.0 / FPS
GOP_MS = 4 * FRAME_MS  # 166.7ms 实时线

STAGES = [
    dict(idx=0, name="阶段1: 0%丢包(平稳)", gop0=0,   gop1=36,  kind="zero", loss=0.0),
    dict(idx=1, name="阶段2: 10%随机丢包", gop0=36,  gop1=72,  kind="iid",  loss=0.10),
    dict(idx=2, name="阶段3: 20%突发丢包(L=4)", gop0=72,  gop1=120, kind="ge", loss=0.20, burst=4),
    dict(idx=3, name="阶段4: 0%丢包(恢复)", gop0=120, gop1=150, kind="zero", loss=0.0),
    dict(idx=4, name="阶段5: 15%混合丢包(L=3)", gop0=150, gop1=180, kind="ge", loss=0.15, burst=3),
]


def sha256_of(path, nbytes=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        if nbytes is None:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        else:
            h.update(f.read(nbytes))
    return h.hexdigest()


def stage_of_gop(g: int) -> dict:
    for s in STAGES:
        if s['gop0'] <= g < s['gop1']:
            return s
    raise ValueError(g)


def ge_loss_vec(n, mean_loss, burst_len, rng):
    """Gilbert-Elliott 突发丢包：Bad 态丢包，平均突发长度=1/r。"""
    r = 1.0 / burst_len
    p = mean_loss * r / (1.0 - mean_loss) if mean_loss < 1.0 else 1.0
    state = 0
    out = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        if state == 0:
            if rng.random() < p:
                state = 1
        else:
            if rng.random() < r:
                state = 0
        out[i] = 1 if state == 1 else 0
    return out


def iid_loss_vec(n, loss, rng):
    return (rng.random(n) < loss).astype(np.uint8)


def load_model_cuda():
    sha = sha256_of(CKPT)
    assert sha.startswith(CKPT_SHA_PREFIX), f"weight sha mismatch: {sha[:16]}"
    mdl, meta = load_model(CKPT, 'cuda')
    mdl.eval()
    return mdl, dict(sha256=sha, meta=str(meta)[:200])


# ---------------- 视频 I/O ----------------
VIDEO = ROOT / "_桌面主副本_PING班课程" / "PING_PAW_6BIT" / "inputs" / "paw_patrol_3min_24fps_with_audio.mp4"


def read_all_frames(path, n=N_FRAME, fps=FPS):
    """顺序读取前 n 帧，返回 RGB list。真实连续不重复帧。"""
    import cv2
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    idx = 0
    while len(frames) < n:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    assert len(frames) == n, f"video shorter than {n} frames: {len(frames)}"
    return frames


def letterbox(frames):
    """letterbox 到 256x256，返回 float RGB (N,4? no) 与 mask。输入 N 帧。"""
    import cv2
    out = np.zeros((len(frames), 256, 256, 3), dtype=np.float32)
    mask = np.zeros((len(frames), 256, 256), dtype=bool)
    for t, fr in enumerate(frames):
        h, w = fr.shape[:2]
        s = min(256 / w, 256 / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        rs = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        x0, y0 = (256 - nw) // 2, (256 - nh) // 2
        out[t, y0:y0 + nh, x0:x0 + nw] = rs.astype(np.float32) / 255.0
        mask[t, y0:y0 + nh, x0:x0 + nw] = True
    return out, mask


# ---------------- 指标 ----------------
def psnr_frame(a, b, mask):
    """a,b: (H,W,3) float[0,1]; mask: (H,W) bool。letterbox 有效区。"""
    d = (a - b)[mask]
    mse = float(np.mean(d * d))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def codes_to_value(a, device='cuda'):
    return -1.0 + torch.from_numpy(np.asarray(a)).float().to(device) * (2.0 / 63.0)


# ---------------- SCV1 包级重组 ----------------
def payload_of(pkt):
    return pkt[HEADER.size:]


def parse_scv(pkt):
    magic, ver, index, group, bits, offset, count, total, *tail = HEADER.unpack(pkt[:HEADER.size])
    return dict(group=group, index=index, offset=offset, count=count, total=total,
                payload=pkt[HEADER.size:])


def unpack_codes_from_packet(pkt, total_codes, group_seed_base=42):
    """从 SCV1 包 payload 解出 codes，按 offset/perm 还原到 total_codes 向量。"""
    d = parse_scv(pkt)
    vals = np.unpackbits(np.frombuffer(d['payload'], np.uint8))[:d['count'] * 6].reshape(d['count'], 6)
    codes_ = (vals * (1 << np.arange(5, -1, -1))).sum(1).astype(np.uint8)
    pseed = (group_seed_base + d['index'] * 1009 + d['group'] * 1000003) % (2 ** 32)
    perm = np.random.default_rng(pseed).permutation(total_codes)
    a = np.zeros(total_codes, dtype=np.uint8)
    have = np.zeros(total_codes, dtype=bool)
    a[perm[d['offset']:d['offset'] + d['count']]] = codes_
    have[perm[d['offset']:d['offset'] + d['count']]] = True
    return a, have


def rebuild_base(base_pkts):
    total = math.prod(SHAPES[0])  # 8192
    a = np.zeros(total, dtype=np.uint8)
    have = np.zeros(total, dtype=bool)
    for p in base_pkts:
        x, h = unpack_codes_from_packet(p, total)
        a[h] = x[h]
        have |= h
    return a, have


def rebuild_enh(enh_pkts, gop=0):
    """增强层 5 组，每组 SHAPES[g]=(1,3,4,16,16)=3072 codes。返回 (24576 codes, have)。"""
    per = math.prod(SHAPES[1])  # 3072
    total = GROUPS * per
    a = np.zeros(total, dtype=np.uint8)
    have = np.zeros(total, dtype=bool)
    for p in enh_pkts:
        d = parse_scv(p)
        g = d['group']
        if not (1 <= g <= GROUPS):
            continue
        x, h = unpack_codes_from_packet(p, per, group_seed_base=42)
        base = (g - 1) * per
        a[base:base + per][h] = x[h]
        have[base:base + per][h] = True
    return a, have


# ---------------- RS 校验包（与 gemini_iter 蓝本一致）----------------
def make_parity_packets(base_packets, gop, m):
    pays = [payload_of(p) for p in base_packets]
    L = max(len(p) for p in pays)
    blocks = [np.frombuffer(p.ljust(L, b'\x00'), np.uint8) for p in pays]
    parity, _ = rs_fec.encode(blocks, m)  # returns data(m=6)+parity, len 6+m
    pkts = [RS_HEADER.pack(RS_MAGIC, gop, r, 0) + parity[BASE_N + r].tobytes() for r in range(m)]
    return pkts, pays, L


def rs_recover_base(recv_base_pays, recv_par_pkts, L, k=BASE_N):
    present = [b is not None for b in recv_base_pays] + [p is not None for p in recv_par_pkts]
    def norm(b, is_par):
        v = np.zeros(L, dtype=np.uint8)
        if b is not None:
            raw = np.frombuffer(b if not is_par else b[RS_HEADER.size:], np.uint8)[:L]
            v[:len(raw)] = raw
        return v
    all_blocks = [norm(b, False) for b in recv_base_pays] + [norm(p, True) for p in recv_par_pkts]
    return rs_fec.decode(all_blocks, present, k, L), present


# ---------------- UDP ----------------
class UDPLink:
    """长生命周期 UDP socket，避免短命 socket 在回环下丢包。
    - 正向：每个 GOP 临时 bind rx（收完即关），因为正向是请求-响应式单发单收。
    - 反向反馈：常驻 fb_rx（bind PORT_FB）+ 常驻 fb_tx，跨 GOP 复用，保证因果反馈可达。
    """
    def __init__(self, port_send, port_fb):
        self.port_send = port_send
        self.port_fb = port_fb
        # 常驻反馈 socket：发送端 drain 用 fb_rx，接收端 send 用 fb_tx
        self.fb_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.fb_rx.bind(('127.0.0.1', self.port_fb))
        self.fb_rx.settimeout(0.001)
        self.fb_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_forward(self, slots, loss_vec):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        r = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        r.bind(('127.0.0.1', self.port_send)); r.settimeout(0.8)
        recv = []
        n_expect = int(np.sum(1 - np.asarray(loss_vec)))
        def fn():
            for _ in range(n_expect):
                try:
                    d, _ = r.recvfrom(65535); recv.append(d)
                except socket.timeout:
                    break
        t = threading.Thread(target=fn); t.start()
        time.sleep(0.002)
        for pkt, lost in zip(slots, loss_vec):
            if not int(lost):
                s.sendto(pkt, ('127.0.0.1', self.port_send))
        t.join(timeout=1.5); s.close(); r.close()
        return [bytes(x) for x in recv]

    def send_feedback(self, payload, drop):
        if drop:
            return False
        self.fb_tx.sendto(payload, ('127.0.0.1', self.port_fb))
        return True

    def drain_feedback(self, timeout_ms=8):
        self.fb_rx.settimeout(max(timeout_ms, 1) / 1000.0)
        got = []
        while True:
            try:
                d, _ = self.fb_rx.recvfrom(65535); got.append(parse_feedback(d))
            except socket.timeout:
                break
        return got

    def close(self):
        try: self.fb_rx.close()
        except Exception: pass
        try: self.fb_tx.close()
        except Exception: pass


def make_feedback(gop_idx, bitmaps3, decodable):
    """bitmaps3: 长度3，每个是21槽位图(1=丢包)，bitmaps3[0]必须是本GOP位图。"""
    bm = [sum((int(x) & 1) << k for k, x in enumerate(list(b)[:FB_BITMAP_BITS])) for b in bitmaps3]
    return struct.pack(FB_FMT, int(gop_idx) & 0xFFFF, bm[0], bm[1], bm[2], int(bool(decodable)))


def parse_feedback(payload):
    gop_idx, b0, b1, b2, dec = struct.unpack(FB_FMT, payload[:FB_PAYLOAD_LEN])
    return dict(gop_idx=int(gop_idx),
                bitmaps3=[[(b >> k) & 1 for k in range(FB_BITMAP_BITS)] for b in (b0, b1, b2)],
                decodable=bool(dec))


# ---------------- 动态 RS 控制律（严格因果：仅用反馈位图）----------------
def choose_n_from_phat(p_hat):
    if p_hat < 0.01:
        return 6
    if p_hat < 0.03:
        return 7
    if p_hat < 0.10:
        return 8
    return 10


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
