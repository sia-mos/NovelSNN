"""Train and test SpikeCQA (ours), MS2GCAN or another comparison model on one scene, one seed, same split.

python run.py --data PU.npz --name PU --model cqa --out results/PU_spikecqa.json
npz (see prepare.py): data [H,W,S], tr [H,W], te [H,W]; 0 = unlabelled, classes from 1.
"""
import argparse, copy, importlib.util, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import baselines, selftrain

BASE = {'PU': dict(size=19, K_hop=2, hidden=32, bs=64),      # MS2GCAN authors' settings
        'HU': dict(size=13, K_hop=1, hidden=96, bs=32),
        'WHLK': dict(size=15, K_hop=1, hidden=48, bs=32)}
# Chosen on development data only: two Salinas splits and Indian Pines (few labels), held-out Houston TRAINING regions.
FEW = dict(sizes=[11, 19, 27], size=19, steps=300, steps2=400, lr=3e-3, noise=.03, mix=0, frac=.5, r=4, sigma=.2, iters=1, final='student+smooth')
CQA = {'PU': FEW, 'WHLK': FEW, 'HU': dict(FEW, sizes=[27], steps=800, steps2=0, noise=.1, mix=.2, final='teacher27')}


def scores(y, p, C):
    cm = confusion_matrix(y, p, labels=range(C)).astype(float)
    n, rec = cm.sum(), np.diag(cm) / np.maximum(cm.sum(1), 1)
    oa, pe = np.trace(cm) / n, (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return dict(OA=oa, AA=rec[cm.sum(1) > 0].mean(), kappa=(oa - pe) / (1 - pe), per_class=rec.tolist())


def ms2gcan(X, tr, te, C, a):
    """Authors' model file and recipe; returns predictions at te>0."""
    c = BASE[a.name]; H, W, S = X.shape; R, bs = c['size'] // 2, c['bs']
    spec = importlib.util.spec_from_file_location('MS2GCAN', Path(a.baseline_dir) / 'MS2GCAN.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    net = m.MS2GCAN(T=3, img_size=c['size'], num_cls=C, input_dim=S, hidden=c['hidden'], gcn_layers=2, K_hop=c['K_hop'], use_cupy=False)
    P, o = torch.from_numpy(np.pad(X, ((R, R), (R, R), (0, 0)))), torch.arange(2 * R + 1)

    def patches(l):
        i, j = torch.as_tensor(l[:, 0]), torch.as_tensor(l[:, 1])
        return P[(i[:, None] + o)[:, :, None], (j[:, None] + o)[:, None, :]].flatten(1, 2)

    ltr, lte, Y = np.argwhere(tr > 0), np.argwhere(te > 0), torch.as_tensor(tr[tr > 0] - 1)
    n = len(ltr); spe = max(1, n // bs + (n % bs > 1)); best = 1e9
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * .01)
    for e in range(a.epochs):
        net.train(); tot, perm = 0, np.random.permutation(n)
        for b in range(spe):
            idx = perm[b * bs:(b + 1) * bs]; loss = F.cross_entropy(net(patches(ltr[idx])), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sch.step()
        if tot < best: best, state = tot, copy.deepcopy(net.state_dict())
        if e % 20 == 0 or e == a.epochs - 1: print(f'{a.name} ms2gcan ep {e+1}/{a.epochs} loss {tot/spe:.4f}', flush=True)
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return np.concatenate([net(patches(lte[i:i + 256])).argmax(1).numpy() for i in range(0, len(lte), 256)]), net


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True); a.add_argument('--name', required=True, help='PU, HU or WHLK')
    a.add_argument('--model', choices=['cqa', 'ms2gcan', 'svm', *baselines.NETS], required=True); a.add_argument('--out', required=True)
    a.add_argument('--baseline-dir', help='folder holding MS2GCAN.py')
    a.add_argument('--epochs', type=int, default=200, help='baseline'); a.add_argument('--lr', type=float, default=1e-4, help='baseline')
    a.add_argument('--steps', type=int, default=500, help='other networks')
    a.add_argument('--seed', type=int, default=0); a.add_argument('--threads', type=int, default=4)
    a = a.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    z = np.load(a.data); X, tr, te = z['data'].astype(np.float32), z['tr'].astype(int), z['te'].astype(int)
    assert not ((tr > 0) & (te > 0)).any(), 'train/test overlap'
    C, s = int(max(tr.max(), te.max())), X.shape
    X = X.reshape(-1, s[-1]); X = ((X - X.mean(0)) / (X.std(0) + 1e-8)).reshape(s)
    yte, t0, extra = te[te > 0] - 1, time.time(), {}
    if a.model == 'cqa':
        cfg = CQA[a.name]; maps, nets, rate = selftrain.run(X, tr, C, cfg)     # never receives te
        net = nets[-1]                                      # both finals use only the last network at inference
        at = {k: p.argmax(-1).numpy()[te > 0] for k, p in maps.items()}
        pred = at[cfg['final']]
        extra = dict(config=cfg, spike_rate=rate, params_trained=sum(q.numel() for n in nets for q in n.parameters()), stages={k: {m: v for m, v in scores(yte, q, C).items() if m != 'per_class'} for k, q in at.items()})
    elif a.model == 'svm':
        pred, extra = baselines.svm(X, tr, te); net = None
    elif a.model in baselines.NETS:
        pred, net = baselines.network(a.model, X, tr, te, C, a.steps, a.lr); extra = dict(steps=a.steps, lr=a.lr)
    else:
        pred, net = ms2gcan(X, tr, te, C, a); extra = dict(epochs=a.epochs, lr=a.lr)
    r = dict(dataset=a.name, model=a.model, seed=a.seed, n_train=int((tr > 0).sum()), n_test=len(yte), **scores(yte, pred, C),
             params=sum(q.numel() for q in net.parameters()) if net else None, total_s=time.time() - t0, **extra)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != 'per_class'}), flush=True)


main()
