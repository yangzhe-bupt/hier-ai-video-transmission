"""SCV1 datagrams: separately interleaved base(0) and enhancement groups(1..8).

41-byte header retains the original field widths, but magic/group semantics are
NEW. This is deliberately not compatible with the old MVSC two-branch decoder.
"""
import math
import struct
import zlib
import numpy as np
import torch

HEADER = struct.Struct('!4sBIBBIII5HII')
SHAPES = {0: (1,1,32,16,16), **{i:(1,3,4,16,16) for i in range(1,9)}}
IP_UDP_BYTES = 28


def codes(x):
    return torch.round((x.float().clamp(-1,1)+1)/(2.0/63)).to(torch.uint8).cpu().numpy().reshape(-1)


def pack(a):
    binary = ((a[:,None] >> np.arange(5,-1,-1)) & 1).reshape(-1)
    return np.packbits(binary).tobytes()


def unpack(payload, count):
    if len(payload) != math.ceil(count*6/8):
        raise ValueError('Payload length mismatch')
    bits = np.unpackbits(np.frombuffer(payload,dtype=np.uint8))[:count*6]
    return (bits.reshape(count,6)*(1<<np.arange(5,-1,-1))).sum(1).astype(np.uint8)


def packetize(base, enhancement, groups, gop=0, seed=42):
    if base.shape != SHAPES[0] or enhancement.shape != (1,3,32,16,16) or not 0<=groups<=8:
        raise ValueError('Invalid layout/prefix for packetizer')
    values = [(0,base)]+[(i+1,enhancement[:,:,i*4:(i+1)*4]) for i in range(groups)]
    packets=[]
    per_packet=(1200-HEADER.size-IP_UDP_BYTES)*8//6
    for group, tensor in values:
        a=codes(tensor)
        permutation_seed=(seed+gop*1009+group*1000003)%(2**32)
        a=a[np.random.default_rng(permutation_seed).permutation(a.size)]
        for offset in range(0,a.size,per_packet):
            piece=a[offset:offset+per_packet]; payload=pack(piece)
            packets.append(HEADER.pack(b'SCV1',1,gop,group,6,offset,len(piece),a.size,
                                      *SHAPES[group],permutation_seed,zlib.crc32(payload))+payload)
    return packets


def receive(packets, groups, gop=0, seed=42):
    if type(groups) is not int or not 0<=groups<=8:raise ValueError('Invalid declared prefix')
    arrays={group:np.zeros(math.prod(shape),dtype=np.uint8) for group,shape in SHAPES.items()}
    missing={group:np.ones(math.prod(shape),dtype=bool) for group,shape in SHAPES.items()}
    for packet in packets:
        if len(packet)<HEADER.size or len(packet)+28>1200:
            raise ValueError('Invalid datagram length')
        magic,version,index,group,bits,offset,count,total,*tail=HEADER.unpack(packet[:HEADER.size])
        shape=tuple(tail[:5]); pseed,crc=tail[5:]
        expected_seed=(seed+gop*1009+group*1000003)%(2**32)
        payload=packet[HEADER.size:]
        if (magic!=b'SCV1' or version!=1 or index!=gop or bits!=6 or group not in SHAPES
                or group>groups or shape!=SHAPES[group] or total!=math.prod(shape)
                or pseed!=expected_seed or count<=0 or offset+count>total or zlib.crc32(payload)!=crc):
            raise ValueError('Invalid group/GOP/CRC/shape')
        values=unpack(payload,count); sl=slice(offset,offset+count)
        occupied=~missing[group][sl]
        if np.any(arrays[group][sl][occupied]!=values[occupied]):
            raise ValueError('Conflicting duplicate')
        arrays[group][sl]=values; missing[group][sl]=False
    recovered={}; masks={}
    for group,shape in SHAPES.items():
        permutation=np.random.default_rng((seed+gop*1009+group*1000003)%(2**32)).permutation(math.prod(shape))
        a=np.empty_like(arrays[group]); m=np.empty_like(missing[group])
        a[permutation]=arrays[group]; m[permutation]=missing[group]
        masks[group]=torch.from_numpy(m.reshape(shape))
        value=-1+torch.from_numpy(a.reshape(shape)).float()*(2.0/63)
        recovered[group]=value.masked_fill(masks[group],0)
    enhancement=torch.cat([recovered[i] for i in range(1,9)],dim=2)
    return recovered[0],enhancement,masks


def audit_rate(groups, fps=24, control_reserve=1200):
    packets=packetize(torch.zeros(SHAPES[0]),torch.zeros(1,3,32,16,16),groups)
    payload=sum(len(p)-HEADER.size for p in packets)
    data=sum(len(p)+28 for p in packets)
    factor=8*fps/4/1e6
    return dict(groups=groups,packets_per_gop=len(packets),payload_bytes_per_gop=payload,
                data_wire_bytes_per_gop=data,payload_mbps=payload*factor,
                data_with_headers_mbps=data*factor,
                control_feedback_reserve_bytes_per_gop=control_reserve,
                estimated_total_mbps=(data+control_reserve)*factor,
                accounting='SCV1 packet bytes + 28-byte IPv4/UDP headers + stated control reserve; no audio',
                measurement='serialized size plus RESERVED controls; not a UDP endpoint measurement')
