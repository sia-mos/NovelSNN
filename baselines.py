"""Comparison models: SVM, HybridSN, SSRN, SpectralFormer, and a plain spiking CNN.

Re-implemented from the published descriptions (not the authors' code). All get the same split;
the networks share one recipe: Adam, cosine schedule, batch 64, rotations/flips, training labels only.
"""
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional, layer, neuron, surrogate


class HybridSN(nn.Module):                      # Roy et al., 2020; input: 30 principal components
    def __init__(self, S, C, size):
        super().__init__()
        c3 = lambda i, o, d: nn.Sequential(nn.Conv3d(i, o, (d, 3, 3)), nn.ReLU())
        self.c3 = nn.Sequential(c3(1, 8, 7), c3(8, 16, 5), c3(16, 32, 3))
        self.c2 = nn.Sequential(nn.Conv2d(32 * (S - 12), 64, 3), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(64 * (size - 8) ** 2, 256), nn.ReLU(), nn.Dropout(.4), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(.4), nn.Linear(128, C))

    def forward(self, x):                       # x [N,h,w,S]
        return self.fc(self.c2(self.c3(x.permute(0, 3, 1, 2).unsqueeze(1)).flatten(1, 2)).flatten(1))


class Res(nn.Module):
    def __init__(self, ch, k, p):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(ch, ch, k, padding=p), nn.BatchNorm3d(ch), nn.ReLU(), nn.Conv3d(ch, ch, k, padding=p), nn.BatchNorm3d(ch))

    def forward(self, x): return F.relu(x + self.f(x))


class SSRN(nn.Module):                          # Zhong et al., 2018
    def __init__(self, S, C, size):
        super().__init__()
        d = (S - 7) // 2 + 1
        self.f = nn.Sequential(
            nn.Conv3d(1, 24, (7, 1, 1), stride=(2, 1, 1)), nn.BatchNorm3d(24), nn.ReLU(),
            Res(24, (7, 1, 1), (3, 0, 0)), Res(24, (7, 1, 1), (3, 0, 0)),
            nn.Conv3d(24, 128, (d, 1, 1)), nn.BatchNorm3d(128), nn.ReLU())
        self.g = nn.Sequential(nn.Conv3d(1, 24, (128, 3, 3)), nn.BatchNorm3d(24), nn.ReLU(),
                               Res(24, (1, 3, 3), (0, 1, 1)), Res(24, (1, 3, 3), (0, 1, 1)))
        self.head = nn.Sequential(nn.Dropout(.5), nn.Linear(24, C))

    def forward(self, x):
        return self.head(self.g(self.f(x.permute(0, 3, 1, 2).unsqueeze(1)).transpose(1, 2)).mean((2, 3, 4)))


class SpectralFormer(nn.Module):                # Hong et al., 2022: group-wise embedding of 3 bands, cross-layer fusion
    def __init__(self, S, C, size, dim=64, depth=5):
        super().__init__()
        self.emb = nn.Linear(3 * size ** 2, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim)); self.pos = nn.Parameter(.02 * torch.randn(1, S + 1, dim))
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(dim, 4, 8, .1, 'gelu', batch_first=True, norm_first=True) for _ in range(depth))
        self.mix = nn.ParameterList(nn.Parameter(torch.tensor([1., 0.])) for _ in range(depth - 2))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, C))

    def forward(self, x):
        b = x.flatten(1, 2).transpose(1, 2)                                       # [N,S,size^2]
        t = self.emb(torch.cat([b.roll(1, 1), b, b.roll(-1, 1)], -1))
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos; hist = []
        for i, blk in enumerate(self.blocks):
            if i >= 2: t = self.mix[i - 2][0] * t + self.mix[i - 2][1] * hist[i - 2]
            t = blk(t); hist.append(t)
        return self.head(t[:, 0])


class SpikingCNN(nn.Module):                    # generic Conv-BN-LIF network, 4 time steps
    def __init__(self, S, C, size, T=4):
        super().__init__(); self.T = T
        lif = lambda: neuron.LIFNode(surrogate_function=surrogate.ATan())
        cb = lambda i, o, k: [layer.Conv2d(i, o, k, padding=k // 2, bias=False), layer.BatchNorm2d(o), lif()]
        self.f = nn.Sequential(*cb(S, 64, 1), *cb(64, 64, 3), layer.MaxPool2d(2), *cb(64, 128, 3), layer.MaxPool2d(2), *cb(128, 128, 3))
        self.head = nn.Linear(128, C); functional.set_step_mode(self, 'm')

    def forward(self, x):
        functional.reset_net(self)
        return self.head(self.f(x.permute(0, 3, 1, 2).unsqueeze(0).expand(self.T, -1, -1, -1, -1)).mean((0, 3, 4)))


NETS = {'hybridsn': (HybridSN, 25), 'ssrn': (SSRN, 7), 'spectralformer': (SpectralFormer, 7), 'spikingcnn': (SpikingCNN, 19)}


def svm(X, tr, te):
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.svm import SVC
    g = GridSearchCV(SVC(), {'C': [1, 10, 100, 1000, 1e4], 'gamma': [1e-4, 1e-3, 1e-2, 1e-1]}, cv=KFold(5, shuffle=True, random_state=0), n_jobs=1)
    g.fit(X[tr > 0], tr[tr > 0] - 1)
    return g.predict(X[te > 0]), g.best_params_


def network(name, X, tr, te, C, steps, lr):
    cls, size = NETS[name]; H, W, S = X.shape; R = size // 2
    if name == 'hybridsn':
        from sklearn.decomposition import PCA
        X = PCA(30, whiten=True, random_state=0).fit_transform(X.reshape(-1, S)).reshape(H, W, 30).astype('f4')
    P, o = torch.from_numpy(np.pad(X, ((R, R), (R, R), (0, 0)))), torch.arange(size)

    def patches(l):
        i, j = torch.as_tensor(l[:, 0]), torch.as_tensor(l[:, 1])
        return P[(i[:, None] + o)[:, :, None], (j[:, None] + o)[:, None, :]]

    net = cls(X.shape[-1], C, size); loc, Y, lte = np.argwhere(tr > 0), torch.as_tensor(tr[tr > 0] - 1), np.argwhere(te > 0)
    opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr * .01); perm = []
    for s in range(steps):
        if len(perm) < min(64, len(loc)): perm = list(np.random.permutation(len(loc)))
        idx, perm = perm[:64], perm[64:]
        x = torch.rot90(patches(loc[idx]), random.randrange(4), (1, 2)); x = x.flip(2) if random.random() < .5 else x
        net.train(); loss = F.cross_entropy(net(x), Y[idx]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (s + 1) % 100 == 0: print(f'{name} step {s+1}/{steps} loss {loss.item():.4f}', flush=True)
    net.eval()
    with torch.no_grad(): return np.concatenate([net(patches(lte[i:i + 256])).argmax(1).numpy() for i in range(0, len(lte), 256)]), net
