"""Self-contained Hybrid V2 architecture. Load the full state_dict strictly before use."""
import torch
from torch import nn
from torch.nn import functional as F
from hybrid_gop import HybridGOP, from_wire

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.res=nn.Sequential(nn.Conv2d(48,48,3,padding=1),nn.GELU(),nn.Conv2d(48,48,3,padding=1))

    def forward(self,x):
        return x+.2*self.res(x)


class Receiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(83,48,3,padding=1),nn.GELU(),Block(),Block(),Block(),
                               nn.Conv2d(48,75,3,padding=1),nn.PixelShuffle(5))
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self,original,levels,dc,frames):
        # No access to source pixels or sender state. 5x5 patches at 720p,
        # GOP context and receiver-side occupancy on a 144x256 feature grid.
        valid=(from_wire(levels)!=0).float()
        maps=torch.cat((valid[:,dc],valid[:,32:68].mean(1,True),valid[:,68:].mean(1,True)),1)
        mask=F.interpolate(maps.T.reshape(1,5,16,16),(144,256),mode="nearest")
        ctx=F.avg_pool2d(original.mean(0,keepdim=True),5,5)
        x=original[frames]
        feat=torch.cat([F.pixel_unshuffle(x-.5,5), (ctx-.5).expand(len(x),-1,-1,-1),
                        mask.expand(len(x),-1,-1,-1)],dim=1)
        delta=.12*self.net(feat).tanh()
        return (x+delta).clamp(0,1)


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=HybridGOP("spatial")
        self.core.requires_grad_(False).eval()
        self.head=Receiver()

    def encode(self,x):
        return self.core.encode(x)

    def decode(self,levels,geometry=None,frames=slice(None)):
        with torch.no_grad():
            original=self.core.decode(levels)
        return self.head(original,levels,self.core.dc,frames)
