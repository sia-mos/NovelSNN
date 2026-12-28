"""SpikeCQA: Spiking Centre-Query Aggregation network for hyperspectral pixels.

MS2GCAN builds an L x L Pearson graph over all L pixels of a patch and then reads
out only the centre node. SpikeCQA queries from the centre only (cost L, not L^2):

 1. a spiking spectral encoder turns every pixel into binary spike trains;
 2. a spiking multi-scale depthwise block adds local spatial structure;
 3. the centre pixel attends to the patch with weights = spectral affinity (raw
    spectra) x spike affinity (spike codes) x learnable distance decay; the
    attended result becomes the query of the next hop;
 4. centre and hop currents drive a LIF layer; logits are averaged over time.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """LIF with learnable per-channel leak and soft reset. Input [T,...,C]."""
    def __init__(self, ch):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        leak, v, out = torch.sigmoid(self.w), 0.0, []
        for xt in x:
            v = leak * v + xt
            s = ATan.apply(v - 1.0)
            v = v - s
            out.append(s)
        return torch.stack(out)


class BN(nn.BatchNorm1d):
    """BatchNorm over the last dimension of any-rank input."""
    def forward(self, x):
        return super().forward(x.reshape(-1, x.shape[-1])).view_as(x)


class SpikeCQA(nn.Module):
    """Input [N,H,W,bands]. The spatial block uses valid convs (margin 2), so a
    whole scene can be encoded once and every pixel classified from it."""
    margin = 2

    def __init__(self, bands, classes, size=19, ch=64, T=3, hops=2, drop=0.2, temp=0.0):
        super().__init__()
        self.T, self.size, self.hops = T, size, hops
        self.fc1, self.bn1 = nn.Linear(bands, 2 * ch, bias=False), BN(2 * ch)
        self.gain = nn.Parameter(torch.linspace(.75, 1.25, T).view(T, 1, 1, 1, 1).repeat(1, 1, 1, 1, 2 * ch))
        self.lif1 = PLIF(2 * ch)
        self.fc2, self.bn2, self.lif2 = nn.Linear(2 * ch, ch, bias=False), BN(ch), PLIF(ch)
        self.dw = nn.ModuleList(nn.Conv2d(ch, ch, k, groups=ch, bias=False) for k in (3, 5))
        self.bn3, self.lif3 = BN(ch), PLIF(ch)
        self.temp = nn.Parameter(torch.full((hops,), float(temp)))   # affinity sharpness (log)
        self.decay = nn.Parameter(torch.full((hops,), -4.0))         # distance decay (log)
        g = torch.arange(size) - size // 2
        self.register_buffer('d2', (g[:, None] ** 2 + g[None] ** 2).flatten().float())
        self.val = nn.ModuleList(nn.Linear(ch, ch, bias=False) for _ in range(hops + 1))
        self.bn4, self.lif4 = BN((hops + 1) * ch), PLIF((hops + 1) * ch)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear((hops + 1) * ch, classes)

    @staticmethod
    def unit(x):
        return F.normalize(x - x.mean(-1, keepdim=True), dim=-1, eps=1e-6)

    def encode(self, x):
        """-> spikes [T,N,h,w,C], rate code [N,h,w,C], spectral code [N,h,w,bands]; h = H - 4."""
        s = self.lif1(self.bn1(self.fc1(x)).unsqueeze(0) * self.gain)
        m = self.bn2(self.fc2(s))
        y = self.lif2(m).flatten(0, 1).permute(0, 3, 1, 2)
        y = self.dw[0](y[..., 1:-1, 1:-1]) + self.dw[1](y)
        y = y.permute(0, 2, 3, 1).reshape(self.T, x.shape[0], *y.shape[2:], -1)
        s = self.lif3(m[:, :, 2:-2, 2:-2] + self.bn3(y))
        return s, self.unit(s.mean(0)), self.unit(x[:, 2:-2, 2:-2])

    def read(self, s, code, raw):
        """Centre-query aggregation. s [T,N,L,C], code [N,L,C], raw [N,L,bands] -> logits."""
        c = s.shape[2] // 2
        q, r, parts = code[:, c], raw[:, c], [self.val[0](s[:, :, c])]
        for h in range(self.hops):
            a = (code @ q[..., None] + raw @ r[..., None]).squeeze(-1)
            w = torch.softmax(self.temp[h].exp() * a - self.decay[h].exp() * self.d2, -1).unsqueeze(1)
            parts.append(self.val[h + 1]((w @ s).squeeze(-2)))
            q = F.normalize(q + (w @ code).squeeze(1), dim=-1)
            r = F.normalize(r + (w @ raw).squeeze(1), dim=-1)
        return self.head(self.drop(self.lif4(self.bn4(torch.cat(parts, -1))))).mean(0)

    def forward(self, x):                       # x [N,size+4,size+4,bands]
        s, code, raw = self.encode(x)
        return self.read(s.flatten(2, 3), code.flatten(1, 2), raw.flatten(1, 2))
