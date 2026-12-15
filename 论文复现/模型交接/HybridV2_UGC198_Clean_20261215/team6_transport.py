"""P6 transport adapter for the 9b6d399 R4 snapshot. Both endpoints must use P6."""
from pathlib import Path
from collections import deque
import math
import struct
import sys
import zlib

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"/"integration"
TEAM=Path(__file__).resolve().parents[3]
JIANG=TEAM/"层次化自适应优化_20261214"
SCV=TEAM/"论文复现"/"模型交接"/"SCV1_1Mbps_20261212"
sys.path[:0]=[str(p) for p in (OUT/"deps_6bit",JIANG/"opt_sprint_20261211/sub3_fec_adapt",
    JIANG/"opt_sprint_r4_20261214/task3_multibit_entropy",JIANG/"opt_sprint_r3_20261212/sub1_tight_budget")]
import rs_fec as rs
import tight_adaptive_v3 as v3
import entropy_v3_multibit as entropy
import zstandard as zstd

# magic, codec, GOP, parity, channels, logical index, base size, model tag, CRC
HEADER=struct.Struct("!2sBIBBBHII")
# Each of the last three 32-bit loss masks has its own packet count.
FEEDBACK=struct.Struct("!2sI3B3IBHH")
K=6
IP=28
BASE=(1,32,16,16)
BASE_BYTES=6144
AUDIO=64
BUDGET=math.floor((1000-AUDIO)*1000/48)-FEEDBACK.size-IP
ZIP=zstd.ZstdCompressor(level=6)
UNZIP=zstd.ZstdDecompressor()


def codes(x):
    return ((x.detach().cpu().float().clamp(-1,1)+1)/(2./63)).round().byte().numpy()[0]


def values(a):
    return -1+torch.from_numpy(a.astype(np.float32,copy=True)).unsqueeze(0)*(2./63)


def pack(a):
    # Four 6-bit codes -> three bytes.
    x=a.reshape(-1,4)
    return np.stack(((x[:,0]<<2)|(x[:,1]>>4),(x[:,1]<<4)|(x[:,2]>>2),
                     (x[:,2]<<6)|x[:,3]),1).tobytes()


def encode(a,temporal):
    raw=pack(a)
    # SCV1 residuals are ordered in time. Hybrid groups are frequency slots.
    blob=entropy.encode_stream(a,6) if temporal else ZIP.compress(a.tobytes())
    return blob if len(blob)<len(raw) else raw


def decode(blob,shape,temporal):
    n=math.prod(shape)
    if len(blob)==n*3//4:
        x=np.frombuffer(blob,dtype=np.uint8).reshape(-1,3)
        return np.stack((x[:,0]>>2,((x[:,0]&3)<<4)|(x[:,1]>>4),
                         ((x[:,1]&15)<<2)|(x[:,2]>>6),x[:,2]&63),1).reshape(shape)
    if not 0<len(blob)<n*3//4:
        raise ValueError("Unexpected payload size")
    if temporal:
        if blob[:14]!=b'VZ'+struct.pack('<BB5H',6,4,*shape,0) or zstd.frame_content_size(blob[14:])!=2*n:
            raise ValueError("Bad R4 temporal shape")
        a=entropy.decode_stream(blob)
    else:
        if zstd.frame_content_size(blob)!=n:
            raise ValueError("Bad coefficient size")
        a=np.frombuffer(UNZIP.decompress(blob,max_output_size=n),dtype=np.uint8).reshape(shape)
    if a.max()>63:
        raise ValueError("Not six-bit codes")
    return a


def order(m,k):
    # Intersperse base and parity among enhancement packets.
    n=K+m+k//2
    pos=np.linspace(0,n-1,K+m,dtype=int)
    ix=np.empty(n,dtype=int)
    ix[pos]=np.arange(K+m)
    ix[np.setdiff1d(np.arange(n),pos)]=np.arange(K+m,n)
    return ix.tolist()


def wire(packets):
    return sum(len(d)+IP for d in packets)


class Session:
    def __init__(self,variant,sha):
        self.variant=variant
        self.tag=int(sha[:8],16)
        self.temporal=variant==1
        self.height=16 if self.temporal else 12
        self.step=4 if self.temporal else 8
        self.levels=tuple(range(0,33,self.step))
        self.shape=(3,2,self.height,16)

    def prepare(self,base,enh):
        if tuple(base.shape)!=(1,*BASE) or tuple(enh.shape)!=(1,3,32,self.height,16):
            raise ValueError("Model tensor layout mismatch")
        c=encode(codes(base),False)
        a=codes(enh)
        chunks=[encode(np.ascontiguousarray(a[:,j:j+2]),self.temporal) for j in range(0,32,2)]
        return c,chunks

    def size(self,prepared,k,m):
        c,chunks=prepared
        return (K+m)*math.ceil(len(c)/K)+sum(map(len,chunks[:k//2]))+(K+m+k//2)*(HEADER.size+IP)

    def send(self,prepared,gop,k,m):
        if k not in self.levels or not 0<=m<=4:
            raise ValueError("Bad tier")
        c,chunks=prepared
        shares=rs.rs_encode(c+bytes(-len(c)%K),m,k=K,backend="zfec")
        parts=shares+chunks[:k//2]
        packets=[]
        for ix in order(m,k):
            header=HEADER.pack(b'P6',self.variant,gop,m,k,ix,len(c),self.tag,0)[:-4]
            payload=parts[ix]
            packet=header+struct.pack('!I',zlib.crc32(header+payload))+payload
            if len(packet)+IP>1200:
                raise ValueError("Packet exceeds MTU budget")
            packets.append(packet)
        if self.size(prepared,k,m)!=wire(packets):
            raise ValueError("Rate accounting mismatch")
        return packets

    def receive(self,packets,gop):
        # No transmitted feature tensor, energy order or original byte string required.
        spec=None
        parts={}
        for pkt in packets:
            if not HEADER.size<len(pkt)<=1200-IP:
                continue
            magic,v,g,m,k,i,size,tag,crc=HEADER.unpack_from(pkt)
            payload=pkt[HEADER.size:]
            if magic!=b'P6' or g!=gop or zlib.crc32(pkt[:HEADER.size-4]+payload)!=crc:
                continue
            if (v,tag)!=(self.variant,self.tag):
                raise ValueError("Codec/weight mismatch")
            if k not in self.levels or m>4 or i>=K+m+k//2 or not 0<size<=BASE_BYTES:
                raise ValueError("Invalid P6 fragment header")
            if i<K+m and len(payload)!=math.ceil(size/K):
                raise ValueError("Invalid shard")
            if spec is not None and spec!=(m,k,size):
                raise ValueError("Conflicting session")
            if i in parts and parts[i]!=payload:
                raise ValueError("Conflicting duplicate")
            spec=m,k,size
            parts[i]=payload
        if spec is None:
            return None,[],None
        m,k,size=spec
        lost=[int(i not in parts) for i in order(m,k)]
        c=rs.rs_decode({i:b for i,b in parts.items() if i<K+m},k=K,total=K+m,backend='zfec')
        if c is None:
            return None,lost,k
        base=values(decode(c[:size],BASE,False))
        residual=torch.zeros(1,3,32,self.height,16)
        for j in range(k//2):
            if K+m+j in parts:
                residual[:,:,2*j:2*j+2]=values(decode(parts[K+m+j],self.shape,self.temporal))
        return [base,residual],lost,k


def feedback(gop,history,ok,received,span_ms=0):
    rows=(list(history)+[[],[],[]])[:3]
    if any(len(x)>32 for x in rows):
        raise ValueError("GOP exceeds 32 feedback bits")
    words=[sum(int(b)<<i for i,b in enumerate(row)) for row in rows]
    return FEEDBACK.pack(b'F6',gop,*map(len,rows),*words,int(ok),received,min(65535,int(span_ms)))


class Controller:
    """V3 loss estimator and expected utility, with the actual P6 interleave and byte costs."""
    def __init__(self,session,curve,black):
        self.session,self.curve,self.black=session,curve,black
        self.last=-1
        self.budget=BUDGET
        self.window=deque(maxlen=2)
        self.failed=False
        self.m=0

    def update(self,blob,next_gop):
        if blob is None:
            self.m=min(4,self.m+1)
            return
        magic,i,*fields=FEEDBACK.unpack(blob)
        if magic!=b'F6' or i>=next_gop or i<=self.last:
            return
        for j in (2,1,0):
            n=fields[j]
            if n>32:
                raise ValueError("Invalid feedback")
            if i-j>self.last:
                self.window.append([(fields[3+j]>>b)&1 for b in range(n)] or [1]*K)
        self.last=i
        self.failed=not bool(fields[6])
        self.m=0

    def choose(self,prepared):
        p,burst=v3.loss_state([v for row in self.window for v in row])
        if self.failed:
            p=max(p,.10)
        rng=np.random.default_rng(42)
        state=rng.random(1024)<p
        transitions=[]
        stay=1-1/max(1.,burst)
        enter=min(1.,p*(1-stay)/max(1e-6,1-p))
        for _ in range(26):
            transitions.append(state)
            state=rng.random(1024)<np.where(state,stay,enter)
        matrix=np.stack(transitions,axis=1)
        choices=[]
        for m in range(self.m,5):
            for k in self.session.levels:
                size=self.session.size(prepared,k,m)
                if size>self.budget:
                    continue
                pos=[j for j,ix in enumerate(order(m,k)) if ix<K+m]
                pr=float((matrix[:,pos].sum(1)<=m).mean())
                utility=pr*self.curve[k]+(1-pr)*self.black
                choices.append((utility,-size,k,m))
        _,_,k,m=max(choices)
        return k,m
