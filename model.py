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
    def __init__(self, bands, classes, size, ch=64, T=3, hops=2, drop=0.2, spatial=True, spec=True, temp=2.0, sym=False):
        super().__init__()
        self.T, self.size, self.hops, self.spatial, self.spec, self.sym = T, size, hops, spatial, spec, sym
        self.fc1, self.bn1 = nn.Linear(bands, 2 * ch, bias=False), BN(2 * ch)
        self.gain = nn.Parameter(torch.linspace(.75, 1.25, T).view(T, 1, 1, 1).repeat(1, 1, 1, 2 * ch))
        self.lif1 = PLIF(2 * ch)
        self.fc2, self.bn2, self.lif2 = nn.Linear(2 * ch, ch, bias=False), BN(ch), PLIF(ch)
        if spatial:
            self.dw = nn.ModuleList(nn.Conv2d(ch, ch, k, padding=k // 2, groups=ch, bias=False) for k in (3, 5))
            self.bn3, self.lif3 = BN(ch), PLIF(ch)
        self.temp = nn.Parameter(torch.full((hops,), float(temp)))       # affinity sharpness (log)
        self.decay = nn.Parameter(torch.full((hops,), -4.0))     # distance decay (log)
        g = torch.arange(size) - size // 2
        self.register_buffer('d2', (g[:, None] ** 2 + g[None] ** 2).flatten().float())
        self.val = nn.ModuleList(nn.Linear(ch, ch, bias=False) for _ in range(hops + 1))
        self.bn4, self.lif4 = BN((hops + 1) * ch), PLIF((hops + 1) * ch)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear((hops + 1) * ch, classes)

    @staticmethod
    def unit(x):
        return F.normalize(x - x.mean(-1, keepdim=True), dim=-1, eps=1e-6)

    def conv(self, c, y):
        w = c.weight
        if self.sym:                                        # average over the 8 rotations/flips: D4-invariant model
            w = (w + w.flip(-1)) / 2
            w = sum(torch.rot90(w, k, (2, 3)) for k in range(4)) / 4
        return F.conv2d(y, w, padding=c.padding, groups=c.groups)

    def forward(self, x):                                   # [N,L,bands]
        N, L, _ = x.shape
        cur = self.bn1(self.fc1(x)).unsqueeze(0) * self.gain
        s = self.lif1(cur)
        m = self.bn2(self.fc2(s))
        s = self.lif2(m)
        if self.spatial:
            y = s.flatten(0, 1).transpose(1, 2).reshape(self.T * N, -1, self.size, self.size)
            y = sum(self.conv(c, y) for c in self.dw).flatten(2).transpose(1, 2).reshape(self.T, N, L, -1)
            s = self.lif3(m + self.bn3(y))
        c = L // 2
        code = self.unit(s.mean(0))                         # firing-rate code [N,L,C]
        raw = self.unit(x)
        q, r, parts = code[:, c], raw[:, c], [self.val[0](s[:, :, c])]
        for h in range(self.hops):
            a = torch.einsum('nlc,nc->nl', code, q)
            if self.spec:
                a = a + torch.einsum('nlc,nc->nl', raw, r)
            w = torch.softmax(self.temp[h].exp() * a - self.decay[h].exp() * self.d2, -1)
            parts.append(self.val[h + 1](torch.einsum('nl,tnlc->tnc', w, s)))
            q = F.normalize(q + torch.einsum('nl,nlc->nc', w, code), dim=-1)
            r = F.normalize(r + torch.einsum('nl,nlc->nc', w, raw), dim=-1)
        z = self.lif4(self.bn4(torch.cat(parts, -1)))
        return self.head(self.drop(z)).mean(0)
