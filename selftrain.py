"""SpikeCQA training: supervised stage, scene prediction, affinity smoothing, student stage.

Only training labels are used. Scene-wide steps see the spectra of all pixels
(transductive); they never see test labels or which pixels are test pixels.
"""
import copy, random
import numpy as np
import torch
import torch.nn.functional as F
from model import SpikeCQA, PLIF


class Scene:
    def __init__(self, X, size):
        self.H, self.W, self.S = X.shape
        self.R = size // 2; self.P = self.R + SpikeCQA.margin
        self.X = torch.from_numpy(np.pad(X, ((self.P,) * 2, (self.P,) * 2, (0, 0))))
        self.o = torch.arange(2 * self.P + 1)

    def patches(self, loc):
        i, j = torch.as_tensor(loc[:, 0]), torch.as_tensor(loc[:, 1])
        return self.X[(i[:, None] + self.o)[:, :, None], (j[:, None] + self.o)[:, None, :]]


@torch.no_grad()
def predict(net, sc, tile=48):
    """Class probabilities [H,W,C] for the whole scene; identical to per-patch prediction."""
    net.eval(); K = 2 * sc.R + 1; o = torch.arange(K); out = []
    for i0 in range(0, sc.H, tile):
        n = min(tile, sc.H - i0); cols = []
        for j0 in range(0, sc.W, tile):
            m = min(tile, sc.W - j0)
            s, code, raw = net.encode(sc.X[None, i0:i0 + n + 2 * sc.P, j0:j0 + m + 2 * sc.P])
            ii, jj = [t.flatten() for t in torch.meshgrid(torch.arange(n), torch.arange(m), indexing='ij')]
            pr = []
            for b in range(0, len(ii), 256):
                a = (ii[b:b + 256, None] + o)[:, :, None]; c = (jj[b:b + 256, None] + o)[:, None, :]
                pr.append(net.read(s[:, 0][:, a, c].flatten(2, 3), code[0][a, c].flatten(1, 2), raw[0][a, c].flatten(1, 2)))
            cols.append(torch.cat(pr).softmax(-1).view(n, m, -1))
        out.append(torch.cat(cols, 1))
    return torch.cat(out)


@torch.no_grad()
def smooth(p, X, r=5, sigma=0.5, iters=3, comps=10):
    """Average probabilities over spectrally similar neighbours (joint bilateral filter)."""
    H, W, S = X.shape; x = torch.from_numpy(X).reshape(-1, S); x = x - x.mean(0)
    val, vec = torch.linalg.eigh((x.T @ x) / len(x))
    g = x @ vec[:, -comps:]; g = (g / val[-comps:].sum().sqrt()).view(H, W, -1)
    for _ in range(iters):
        num, den = torch.zeros_like(p), torch.zeros(H, W, 1)
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                a = (slice(max(0, di), H + min(0, di)), slice(max(0, dj), W + min(0, dj)))
                b = (slice(max(0, -di), H + min(0, -di)), slice(max(0, -dj), W + min(0, -dj)))
                w = torch.exp(-((g[a] - g[b]) ** 2).sum(-1, keepdim=True) / (2 * sigma ** 2) - (di * di + dj * dj) / (2 * r * r / 2))
                num[a] += w * p[b]; den[a] += w
        p = num / den
    return p


def fit(net, sc, loc, y, steps, lr, noise, mix, pseudo=None, log='', bs=64):
    opt = torch.optim.AdamW(net.parameters(), 1e-9, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.15)
    ema, perm, n = copy.deepcopy(net), [], len(loc)
    for step in range(1, steps + 1):
        if len(perm) < min(bs, n): perm = list(np.random.permutation(n))
        idx, perm = perm[:bs], perm[bs:]
        l, t = loc[idx], y[idx]
        if pseudo is not None:                   # class-balanced draw of pseudo-labelled pixels
            cs = np.random.choice(list(pseudo), bs)
            l = np.concatenate([l, np.stack([pseudo[c][np.random.randint(len(pseudo[c]))] for c in cs])]); t = np.concatenate([t, cs])
        x, t = sc.patches(l), torch.as_tensor(t)
        x = torch.rot90(x, random.randrange(4), (1, 2))
        if random.random() < .5: x = x.flip(2)
        N = len(x); x = x * (1 + noise * torch.randn(N, 1, 1, 1)) + noise * torch.randn(N, 1, 1, x.shape[-1]) + .03 * torch.randn_like(x)
        lam = float(np.random.beta(mix, mix)) if mix else 1.; q = torch.randperm(N)
        net.train(); o = net(lam * x + (1 - lam) * x[q] if mix else x)
        loss = lam * F.cross_entropy(o, t, label_smoothing=.05) + (1 - lam) * F.cross_entropy(o, t[q], label_smoothing=.05)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        d = min(.995, step / (step + 10))
        with torch.no_grad():
            for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)
        if step % 100 == 0: print(f'{log} step {step}/{steps} loss {loss.item():.4f}', flush=True)
    return ema.eval()


def confident(p, frac=.5):
    """Most confident `frac` of pixels of each predicted class."""
    conf, lab = p.max(-1); out = {}
    for c in lab.unique().tolist():
        t = conf[lab == c].quantile(1 - frac) if (lab == c).sum() < 1e7 else 0
        out[c] = ((lab == c) & (conf >= t)).nonzero().numpy()
    return out


def run(X, tr, C, cfg):
    """-> dict stage -> [H,W,C] probabilities, nets, spike rate. Teachers use several window sizes."""
    loc, y = np.argwhere(tr > 0), tr[tr > 0] - 1
    maps, sm, nets = {}, lambda p: smooth(p, X, cfg['r'], cfg['sigma'], cfg['iters']), []

    def stage(size, steps, pseudo, log):
        sc = Scene(X, size); net = SpikeCQA(sc.S, C, size, **cfg.get('opt', {}))
        net = fit(net, sc, loc, y, steps, cfg['lr'], cfg['noise'], cfg['mix'], pseudo, log=log)
        nets.append((net, sc)); return predict(net, sc)

    ps = []
    for z in cfg['sizes']:
        ps.append(stage(z, cfg['steps'], None, f'teacher{z}')); maps[f'teacher{z}'] = ps[-1]
    t = sum(ps) / len(ps); maps['teachers'] = t; ts = sm(t); maps['teachers+smooth'] = ts
    st = ps[-1]
    if cfg['steps2']:
        st = stage(cfg['size'], cfg['steps2'], confident(ts, cfg['frac']), 'student')
        maps['student'] = st; maps['student+smooth'] = sm(st)
        maps['all'] = (t + st) / 2; maps['all+smooth'] = sm(maps['all'])
    rates = []; net, sc = nets[-1]
    hs = [m.register_forward_hook(lambda m, i, o: rates.append(o.mean().item())) for m in net.modules() if isinstance(m, PLIF)]
    with torch.no_grad(): a = net(sc.patches(loc[:256])).softmax(-1)
    for h in hs: h.remove()
    b = st[loc[:256, 0], loc[:256, 1]]
    print(f'scene vs patch: max diff {(a - b).abs().max().item():.2e}, spread {b.std(0).mean().item():.3f}', flush=True)
    return maps, [n for n, _ in nets], float(np.mean(rates))
