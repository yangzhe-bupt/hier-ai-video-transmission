"""Real UDP byte-stream experiment with physical-layer interleaving (Gemini round-3 priority 1).

- Uses SCV1's REAL packetize() to produce genuine 1200B datagrams.
- base 6 packets + 2 RS parity packets (=8 base-related) interleaved among 21 wire slots;
  13 enhancement packets fill the rest. Equal 21-slot budget vs no-protection 21 packets.
- Sends over REAL 127.0.0.1 UDP with an application-layer loss trace (deterministic drop at sender).
- Receiver RS-decodes base from any 6 of 8 base-related packets; enhancement missing -> neutral code.
- Compares interleaved layout vs clustered layout under GE burst loss.
"""
import sys, json, math, socket, struct, time, threading, os
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3] / "论文复现" / "模型交接" / "SCV1_1Mbps_20261212"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalable.runtime import configure, sha256
configure()
from scalable.model import load_model
from scalable.packets import codes, packetize, HEADER, IP_UDP_BYTES
import rs_fec
import cv2

torch.set_num_threads(4)
RS_MAGIC = b'RS01'
RS_HEADER = struct.Struct('!4sIIH')  # magic, gop, idx, crc16(payload)
GROUPS = 5
PORT = 19731
NEUTRAL_CODE = 32


def read_gop(path, start_frame):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS)
    idxs = [int(math.floor((start_frame + t) * fps / 24 + 1e-6)) for t in range(4)]
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
        if not ok: cap.release(); return None
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release(); return frames


def preprocess(frames):
    out = np.zeros((4, 256, 256, 3), np.float32); mask = np.zeros((4, 256, 256), bool)
    for t, fr in enumerate(frames):
        h, w = fr.shape[:2]; s = min(256/w, 256/h); nw, nh = int(round(w*s)), int(round(h*s))
        rs = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        x0, y0 = (256-nw)//2, (256-nh)//2
        out[t, y0:y0+nh, x0:x0+nw] = rs.astype(np.float32)/255.0
        mask[t, y0:y0+nh, x0:x0+nw] = True
    return out, mask


def psnr(a, b, mask):
    d = (a-b)[mask]; mse = float(np.mean(d*d))
    return 99.0 if mse <= 1e-12 else 10*math.log10(1.0/mse)


def ge_trace(n, mean_loss, burst_len, seed):
    rng = np.random.default_rng(seed); r = 1.0/burst_len
    p = mean_loss*r/(1-mean_loss); state = 0; loss = np.zeros(n, bool)
    for i in range(n):
        if state == 0:
            if rng.random() < p: state = 1
        else:
            if rng.random() < r: state = 0
        loss[i] = (state == 1)
    return loss


def payload_of(pkt):
    return pkt[HEADER.size:]

def make_parity_packets(base_packets, gop, m=2):
    """RS parity across the 6 base datagram PAYLOADS only; HEADER kept intact by caller."""
    pays = [payload_of(p) for p in base_packets]
    L = max(len(p) for p in pays)
    blocks = [np.frombuffer(p.ljust(L, b'\x00'), np.uint8) for p in pays]
    parity, _ = rs_fec.encode(blocks, m)
    pkts = []
    for r in range(m):
        payload = parity[6+r].tobytes()
        pkts.append(RS_HEADER.pack(RS_MAGIC, gop, r, 0) + payload)
    return pkts, pays, L


def rs_recover_base(recv_base, recv_par, L, k=6):
    """recv_base entries are PAYLOAD bytes (or None); recv_par entries are raw RS packets (or None)."""
    present = [b is not None for b in recv_base] + [p is not None for p in recv_par]
    def norm(b, is_par):
        v = np.zeros(L, np.uint8)
        if b is not None:
            raw = np.frombuffer(b, np.uint8) if not is_par else np.frombuffer(b[RS_HEADER.size:], np.uint8)
            raw = raw[:L]; v[:len(raw)] = raw
        return v
    all_blocks = [norm(b, False) for b in recv_base] + [norm(p, True) for p in recv_par]
    return rs_fec.decode(all_blocks, present, k, L)


def parse_scv(pkt):
    magic,ver,index,group,bits,offset,count,total,*tail = HEADER.unpack(pkt[:HEADER.size])
    return dict(group=group, index=index, offset=offset, count=count, total=total,
                payload=pkt[HEADER.size:])


def rebuild_base_from_packets(base_pkts, orig_shape=(1,1,32,16,16)):
    """Reassemble base codes from raw SCV1 base packets using their offsets."""
    total = math.prod(orig_shape)
    a = np.zeros(total, np.uint8); have = np.zeros(total, bool)
    for p in base_pkts:
        d = parse_scv(p)
        vals = np.unpackbits(np.frombuffer(d['payload'], np.uint8))[:d['count']*6].reshape(d['count'],6)
        codes_ = (vals*(1<<np.arange(5,-1,-1))).sum(1).astype(np.uint8)
        # de-interleave permutation
        pseed = (42 + d['index']*1009 + d['group']*1000003) % (2**32)
        perm = np.random.default_rng(pseed).permutation(total)
        a[perm[d['offset']:d['offset']+d['count']]] = codes_
        have[perm[d['offset']:d['offset']+d['count']]] = True
    return a, have


def codes_to_value(a): return -1.0 + torch.from_numpy(a).float()*(2.0/63)


def send_recv_udp(wire_pkts, loss_vec):
    """Actually send wire packets over 127.0.0.1 UDP, drop per loss_vec at sender, collect at receiver."""
    sock_s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_r = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock_r.bind(('127.0.0.1', PORT)); sock_r.settimeout(2.0)
    recv = []
    def receiver():
        for _ in range(sum(~loss_vec)):
            try:
                data,_ = sock_r.recvfrom(65535); recv.append(data)
            except socket.timeout:
                break
    t = threading.Thread(target=receiver); t.start(); time.sleep(0.1)
    for pkt, lost in zip(wire_pkts, loss_vec):
        if not lost:
            sock_s.sendto(pkt, ('127.0.0.1', PORT))
    t.join(timeout=3); sock_s.close(); sock_r.close()
    return recv


def main():
    nv = int(__import__('os').environ.get('NV','3')); ng = int(__import__('os').environ.get('NG','4'))
    seeds = int(__import__('os').environ.get('SEEDS','3'))
    video_dir = Path(os.environ.get('PING_VIDEO_DIR', 'assets'))
    videos = [
        ('sample', video_dir / 'sample.mp4'),
        ('Johnny', video_dir / 'Johnny.y4m'),
        ('FourPeople', video_dir / 'FourPeople.y4m'),
    ][:nv]
    mdl,_ = load_model(REPO/'weights/scv1_common16_6bit_epoch15.pt','cpu'); mdl.eval()

    gops = []
    for name,path in videos:
        for gi in range(ng):
            fr = read_gop(path, gi*4)
            if fr is None: break
            rgb,mask = preprocess(fr); x = torch.from_numpy(rgb).permute(0,3,1,2).unsqueeze(0).float()
            with torch.no_grad(): base,enh,_ = mdl.encode_features(x)
            pkts = packetize(base, enh, GROUPS, gop=gi)
            gops.append(dict(name=name, gi=gi, x=x, mask=mask, base=base, enh=enh,
                             base_pkts=pkts[:6], enh_pkts=pkts[6:21]))
    print('GOPs:', len(gops), 'base pkt sizes:', [len(p) for p in gops[0]['base_pkts']], flush=True)

    scenarios = [('iid10', iid_trace if False else None, (0.10,)),
                 ('iid20', None, (0.20,)),
                 ('ge10_b4', 'ge', (0.10,4)),
                 ('ge20_b4', 'ge', (0.20,4))]
    def trace(tag, seed):
        if tag=='iid10': return np.random.default_rng(seed).random(21)<0.10
        if tag=='iid20': return np.random.default_rng(seed).random(21)<0.20
        if tag=='ge10_b4': return ge_trace(21,0.10,4,seed)
        return ge_trace(21,0.20,4,seed)

    results=[]
    for tag,_,_ in scenarios:
        for layout in ('clustered','interleaved'):
            for arm in ('NoFEC','BL_FEC'):
                dec=[]; cpsnr=[]
                for seed in range(seeds):
                    for g in gops:
                        loss = trace(tag, seed+g['gi']*101)
                        # build 21-slot layout
                        if arm=='NoFEC':
                            # 21 data packets: 6 base + 15 enh (all data)
                            slots = g['base_pkts'] + g['enh_pkts']  # need 15 enh; only 15 available
                            slot_kind = ['B']*6 + ['E']*15
                        else:
                            par_pkts, blocks, L = make_parity_packets(g['base_pkts'], g['gi'], 2)
                            base_all = g['base_pkts'] + par_pkts  # 8 base-related
                            enh_use = g['enh_pkts'][:13]  # 13 enh (cut 2)
                            if layout=='clustered':
                                slots = base_all + enh_use
                                slot_kind = ['B']*6 + ['P']*2 + ['E']*13
                            else:
                                # interleave 8 base-related evenly among 21 slots at stride ~2-3
                                slots=[None]*21; kinds=[None]*21
                                base_positions=[0,2,5,8,11,14,17,20]  # 8 spread positions
                                bi=0
                                for p in base_positions:
                                    slots[p]=base_all[bi]; kinds[p]='B' if bi<6 else 'P'; bi+=1
                                ei=0
                                for i in range(21):
                                    if slots[i] is None:
                                        slots[i]=enh_use[ei] if ei<len(enh_use) else enh_use[-1]; kinds[i]='E'; ei+=1
                                slot_kind=kinds
                        assert len(slots)==21
                        # actually send over UDP with loss
                        recv = send_recv_udp(slots, loss)
                        # classify received by matching bytes
                        base_recv=[None]*6; par_recv=[None]*2; enh_recv=[]
                        recv_set=[bytes(r) for r in recv]
                        if arm=='NoFEC':
                            for i,p in enumerate(g['base_pkts']):
                                if bytes(p) in recv_set: base_recv[i]=p
                            for p in g['enh_pkts']:
                                if bytes(p) in recv_set: enh_recv.append(p)
                            ok = all(b is not None for b in base_recv)
                            base_codes,_ = rebuild_base_from_packets([b for b in base_recv if b]) if ok else (None,None)
                        else:
                            par_pkts, pays, L = make_parity_packets(g['base_pkts'], g['gi'], 2)
                            for i,p in enumerate(g['base_pkts']):
                                if bytes(p) in recv_set: base_recv[i]=p  # full pkt, keep header
                            for i,p in enumerate(par_pkts):
                                if bytes(p) in recv_set: par_recv[i]=p
                            # RS operates on payloads
                            base_pays = [payload_of(b) if b is not None else None for b in base_recv]
                            got = rs_recover_base(base_pays, par_recv, L, 6)
                            ok = got is not None
                            if ok:
                                # rebuild 6 base packets: original header + recovered payload truncated to original length
                                rebuilt=[]
                                for i in range(6):
                                    hdr = g['base_pkts'][i][:HEADER.size]
                                    pay_len = len(pays[i])
                                    rebuilt.append(bytes(hdr) + bytes(got[i][:pay_len]))
                                base_codes,_ = rebuild_base_from_packets(rebuilt)
                            else:
                                base_codes = None
                            for p in g['enh_pkts'][:13]:
                                if bytes(p) in recv_set: enh_recv.append(p)
                        dec.append(1 if ok else 0)
                        if not ok: continue
                        # decode with base_codes + received enh (map offsets)
                        bv = codes_to_value(base_codes).reshape(1,1,32,16,16)
                        # enh: rebuild from received enh packets into full 5-group layout, missing->neutral
                        total_e = math.prod((1,3,32,16,16)); ea=np.full(total_e,NEUTRAL_CODE,np.uint8)
                        if enh_recv:
                            rec_,have_=rebuild_enh(enh_recv, total_e)
                            ea[have_]=rec_[have_]
                        ev = codes_to_value(ea).reshape(1,3,32,16,16)
                        with torch.no_grad(): out=mdl.decode_features(bv,ev,GROUPS)
                        rec=out[0][0].numpy().transpose(0,2,3,1); gt=g['x'][0].numpy().transpose(0,2,3,1)
                        cpsnr.append(psnr(rec,gt,g['mask']))
                rd=float(np.mean(dec))
                results.append(dict(scenario=tag, layout=layout, arm=arm, n=len(dec),
                                    R_dec=round(rd,4), freeze_ratio=round(1-rd,4),
                                    cond_psnr=round(float(np.mean(cpsnr)),3) if cpsnr else None))
                print(tag, layout, arm, 'R_dec', round(rd,3), 'condPSNR', results[-1]['cond_psnr'], flush=True)
    (Path(__file__).resolve().parents[1] / 'results' / 'udp_wire.json').write_text(
        json.dumps(dict(gops=len(gops),seeds=seeds,results=results,
            note='Real 127.0.0.1 UDP datagrams from SCV1 packetize(); RS parity custom header; loss at sender.'),
            ensure_ascii=False,indent=2),encoding='utf-8')
    print('WROTE udp_wire.json', flush=True)


def rebuild_enh(enh_pkts, total):
    a=np.zeros(total,np.uint8); have=np.zeros(total,bool)
    for p in enh_pkts:
        d=parse_scv(p); g=d['group']
        # enhancement group g (1..5) maps to codes offset (g-1)*per_group
        per=3072; base=(g-1)*per
        vals=np.unpackbits(np.frombuffer(d['payload'],np.uint8))[:d['count']*6].reshape(d['count'],6)
        codes_=(vals*(1<<np.arange(5,-1,-1))).sum(1).astype(np.uint8)
        pseed=(42+d['index']*1009+g*1000003)%(2**32)
        perm=np.random.default_rng(pseed).permutation(per)
        a[base+perm[d['offset']:d['offset']+d['count']]]=codes_
        have[base+perm[d['offset']:d['offset']+d['count']]]=True
    return a,have


if __name__=='__main__': main()
