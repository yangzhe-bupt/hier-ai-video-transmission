"""GOP-local hybrid experiment. The packet shapes match Common32, NOT its learned representation."""
import math
import torch
from torch import nn
from torch.nn import functional as F

# Incremental counts of Y(t=0), Cb(0), Cr(0), Y(1), Y(2), Y(3), Cb(1), Cr(1).
# Frequencies 0..3 refer to the temporal cosine transform of four consecutive frames.
BANDS = {
    "balanced": ((18,4,4,4,1,1,0,0), (19,2,2,6,3,2,1,1), (19,2,2,5,4,2,1,1)),
    "spatial":  ((18,4,4,4,1,1,0,0), (24,3,3,4,1,1,0,0), (26,2,2,2,1,1,1,1)),
}
HW = (288,512)
TILE = (18,32)
CHANNELS = (32,36,36)


def cosine(n, k):
    x = torch.arange(n, dtype=torch.float64) + .5
    return (math.sqrt(2.) if k else 1.) * torch.cos(x * (k * math.pi/n))


def projection(profile):
    # Unit RMS separable functions. The RGB input is centered at 0.5.
    color = torch.tensor([[.299,.587,.114],[-.299/1.772,-.587/1.772,.5],
                          [.5,-.587/1.402,-.114/1.402]],dtype=torch.float64)
    inverse = torch.linalg.inv(color)
    coords = sorted(((y,x) for y in range(18) for x in range(32)),
                    key=lambda yx:(yx[0]*32)**2+(yx[1]*18)**2)
    planes = [(0,0),(0,1),(0,2),(1,0),(2,0),(3,0),(1,1),(1,2)]
    start = [0]*8
    enc, dec, dc = [], [], []
    for size, counts in zip(CHANNELS, BANDS[profile], strict=True):
        assert sum(counts)==size
        for i, count in enumerate(counts):
            t,c = planes[i]
            for y,x in coords[start[i]:start[i]+count]:
                if t==y==x==0:
                    dc.append(len(enc))
                wave = cosine(4,t)[:,None,None,None] * cosine(18,y)[None,None,:,None] * cosine(32,x)[None,None,None,:]
                enc.append((wave*color[c,:,None,None]).flatten()/(4*18*32))
                dec.append((wave*inverse[:,c,None,None]).flatten())
            start[i]+=count
    return torch.stack(enc).float(), torch.stack(dec).float().T.contiguous(), torch.tensor(dc)


def tiles(x):
    return x.reshape(4,3,16,18,16,32).permute(2,4,0,1,3,5).reshape(256,-1)


def untile(x):
    return x.reshape(16,16,4,3,18,32).permute(2,3,0,4,1,5).reshape(4,3,*HW)


def to_wire(v):
    # For each group, 18 coefficients per tile = 3 x 8 x 12 x 16.
    base = v[:,:32].T.reshape(1,1,32,16,16)
    groups = [part.T.reshape(1,3,8,12,16) for part in v[:,32:].split(18,dim=1)]
    return [base.contiguous(), torch.cat(groups,dim=2)]


def from_wire(levels):
    parts = [levels[0].reshape(32,256).T]
    parts.extend(group.reshape(18,256).T for group in levels[1].split(8,dim=2))
    return torch.cat(parts,dim=1)


def correction(inputs, outputs, hidden, depth):
    layers=[nn.Conv2d(inputs,hidden,1),nn.GELU()]
    for _ in range(depth):
        layers.extend([nn.Conv2d(hidden,hidden,3,padding=1),nn.GELU()])
    last=nn.Conv2d(hidden,outputs,1)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers,last)


class HybridGOP(nn.Module):
    def __init__(self,profile):
        super().__init__()
        self.profile=profile
        enc,dec,dc=projection(profile)
        self.register_buffer("analysis",enc)
        self.register_buffer("synthesis",dec)
        self.register_buffer("dc",dc)
        scale=torch.full((1,104),.035)
        scale[:,dc]=.5
        self.register_buffer("scale",scale)
        self.register_buffer("limit",torch.asinh(.5/scale))
        # A four-frame residual prefilter and a separate packet-mask-conditioned receiver.
        self.sender=correction(192,192,48,2)
        self.receiver=correction(12*2+5,12,40,4)
        self.refine=True

    def encode(self,source):
        x=F.interpolate(source,HW,mode="bilinear",align_corners=False,antialias=True)-.5
        if self.refine:
            packed=F.pixel_unshuffle(x.reshape(1,12,*HW),4)
            x=x+.08*F.pixel_shuffle(self.sender(packed),4).reshape_as(x).tanh()
        coeff=F.linear(tiles(x),self.analysis)
        # The neutral coefficient maps to integer code 32. Dequantized 0.0 is
        # reserved for unsent or erased values and is never a legal 6-bit symbol.
        q=(torch.asinh(coeff/self.scale)/self.limit).clamp(-1,1)
        return to_wire((62*q+1)/63)

    def decode(self,levels,geometry=None):
        v=from_wire(levels)
        missing=v==0
        coeff=(self.scale*torch.sinh(((v*63-1)/62)*self.limit)).masked_fill(missing,0.)
        # Restore erased DCs only from available neighbors on the receiver.
        valid=(~missing[:,self.dc]).float().T.reshape(1,3,16,16)
        dc=coeff[:,self.dc].T.reshape(1,3,16,16)
        for _ in range(3):
            weights=F.avg_pool2d(valid,3,1,1)
            fill=F.avg_pool2d(dc,3,1,1)/weights.clamp_min(1e-6)
            dc=torch.where(valid.bool(),dc,fill)
            valid=(weights>0).float()
        coeff=coeff.index_copy(1,self.dc,dc.reshape(3,256).T)
        y=untile(F.linear(coeff,self.synthesis))
        if self.refine:
            side=torch.cat([missing[:,self.dc].float(),missing[:,32:68].float().mean(1,True),
                            missing[:,68:].float().mean(1,True)],dim=1)
            side=F.interpolate(side.T.reshape(1,5,16,16),(144,256),mode="nearest").expand(4,-1,-1,-1)
            features=F.pixel_unshuffle(y,2)
            context=features.mean(0,keepdim=True).expand_as(features)
            delta=self.receiver(torch.cat([features,context,side],1))
            y=y+.2*F.pixel_shuffle(delta,2).tanh()
        return F.interpolate(y+.5,(720,1280),mode="bicubic",align_corners=False).clamp(0,1)
