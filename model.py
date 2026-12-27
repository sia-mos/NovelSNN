"""DS3Net: Dense Spiking Spectral-Spatial network for hyperspectral classification.

Every hidden activation is a binary spike (parametric LIF, soft reset). Residual
connections add currents to membrane inputs, so all convs after the analog
encoder receive binary input. All spatial convs are *valid*, so a (2R+1)^2 patch
maps to one prediction and a whole padded scene gives exactly the same
predictions as patch-by-patch inference in one pass.
"""
import math
import torch
import torch.nn as nn


class ATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1 + (math.pi * v) ** 2)


class PLIF(nn.Module):
    """LIF with learnable per-channel leak; input [T*N,C,H,W]."""
    def __init__(self, ch, T):
        super().__init__()
        self.T = T
        self.w = nn.Parameter(torch.full((1, ch, 1, 1), 0.5))

    def forward(self, x):
        x = x.view(self.T, -1, *x.shape[1:])
        leak, v, out = torch.sigmoid(self.w), 0.0, []
        for t in range(self.T):
            v = leak * v + x[t]
            s = ATan.apply(v - 1.0)
            v = v - s
            out.append(s)
        return torch.cat(out, 0)


class Block(nn.Module):
    """LIF -> parallel depthwise 3x3 (dilation d) + centre path -> LIF -> 1x1."""
    def __init__(self, ch, T, d, drop):
        super().__init__()
        self.d = d
        self.lif1, self.lif2 = PLIF(ch, T), PLIF(2 * ch, T)
        self.dw = nn.Conv2d(ch, ch, 3, dilation=d, groups=ch, bias=False)
        self.pw = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(2 * ch)
        self.mix = nn.Conv2d(2 * ch, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        d = self.d
        s = self.lif1(x)
        h = torch.cat([self.dw(s), self.pw(s[..., d:-d, d:-d])], 1)
        h = self.bn2(self.mix(self.lif2(self.bn1(h))))
        return x[..., d:-d, d:-d] + self.drop(h)


class DS3Net(nn.Module):
    def __init__(self, bands, classes, ch=96, T=3, dilations=(1, 1, 2, 2, 3), drop=0.1):
        super().__init__()
        self.T, self.radius = T, sum(dilations)
        self.enc = nn.Sequential(nn.Conv2d(bands, ch, 1, bias=False), nn.BatchNorm2d(ch))
        # learnable per-step gain/offset makes the constant input vary over time
        self.gain = nn.Parameter(torch.linspace(0.75, 1.25, T).view(T, 1, 1, 1, 1).repeat(1, 1, ch, 1, 1))
        self.offs = nn.Parameter(torch.zeros(T, 1, ch, 1, 1))
        self.blocks = nn.ModuleList(Block(ch, T, d, drop) for d in dilations)
        self.lif = PLIF(ch, T)
        self.head = nn.Conv2d(ch, classes, 1)

    def forward(self, x):                       # x [N,bands,H,W]
        x = (self.enc(x).unsqueeze(0) * self.gain + self.offs).flatten(0, 1)
        for b in self.blocks:
            x = b(x)
        x = self.head(self.lif(x))
        return x.view(self.T, -1, *x.shape[1:]).mean(0)   # [N,classes,h,w]
