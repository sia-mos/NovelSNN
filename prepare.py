"""Raw downloads -> npz with fixed seed-0 splits. python prepare.py RAW_DIR OUT_DIR PU|HU|WHLK"""
import math, sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat

raw, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]


def random_split(gt, count):
    r, tr = np.random.default_rng(0), np.zeros_like(gt)
    for c in range(1, gt.max() + 1):
        ij = np.argwhere(gt == c); ij = ij[r.permutation(len(ij))[:count(len(ij))]]
        tr[tuple(ij.T)] = c
    return tr, np.where(tr > 0, 0, gt)


def bsq(f, bands, dtype):          # LongKou ENVI: 550 lines x 400 samples, BSQ
    return np.fromfile(f, dtype).reshape(bands, 550, 400).transpose(1, 2, 0)


if name == 'PU':                   # authors' `PU_normal` protocol: ceil(0.2%) per class
    X, gt = loadmat(raw / 'PaviaU.mat')['paviaU'], loadmat(raw / 'PaviaU_gt.mat')['paviaU_gt'].astype(int)
    tr, te = random_split(gt, lambda n: math.ceil(.002 * n))
elif name == 'WHLK':               # authors' protocol: 10 per class
    X = bsq(raw / 'LK.bsq', 270, '<f4')
    gt = bsq(raw / 'LK_WHU-Hi-LongKou_gt.bsq', 1, 'u1')[..., 0].astype(int)
    tr, te = random_split(gt, lambda n: 10)
else:                              # Houston 2013: official contest train/test maps
    m = loadmat(raw / 'dfc2013.mat')
    X, tr, te = m['data_hs'], m['train'].astype(int), m['test'].astype(int)
print(name, X.shape, X.dtype, 'min/max', X.min(), X.max(), 'train', np.bincount(tr[tr > 0])[1:], 'test', np.bincount(te[te > 0])[1:])
out.mkdir(parents=True, exist_ok=True)
np.savez(out / f'{name}.npz', data=X.astype('f4'), tr=tr, te=te)
