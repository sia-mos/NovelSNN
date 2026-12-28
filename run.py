"""Train/evaluate SpikeCQA or MS2GCAN on one scene, one seed, same split.

python run.py --data scene.npz --model cqa --out results/x.json
npz: data [H,W,S], tr [H,W], te [H,W] (0 = unlabelled, classes from 1).
--val holds out whole connected TRAINING regions and scores there; test is not touched.
"""
import argparse, copy, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import confusion_matrix
from model import SpikeCQA, PLIF

BASE = {'PU': dict(size=19, K_hop=2, hidden=32, bs=64),      # authors' settings
        'HU': dict(size=13, K_hop=1, hidden=96, bs=32),
        'WHLK': dict(size=15, K_hop=1, hidden=48, bs=32),
        'IP': dict(size=19, K_hop=2, hidden=32, bs=64),      # development scenes, not benchmarks
        'SA': dict(size=19, K_hop=2, hidden=32, bs=64)}


def scores(y, p, C):
    cm = confusion_matrix(y, p, labels=range(C)).astype(float)
    n, rec = cm.sum(), np.diag(cm) / np.maximum(cm.sum(1), 1)
    oa, pe = np.trace(cm) / n, (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return dict(OA=oa, AA=rec[cm.sum(1) > 0].mean(), kappa=(oa - pe) / (1 - pe), per_class=rec.tolist())


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True); a.add_argument('--name', choices=BASE, required=True)
    a.add_argument('--model', choices=['cqa', 'ms2gcan'], required=True)
    a.add_argument('--baseline-dir'); a.add_argument('--out', required=True)
    a.add_argument('--epochs', type=int); a.add_argument('--lr', type=float, default=1e-4, help='baseline lr'); a.add_argument('--steps', type=int, default=2000)
    a.add_argument('--opt', type=json.loads, default={}, help='SpikeCQA kwargs as json')
    a.add_argument('--size', type=int, default=19); a.add_argument('--maxlr', type=float, default=3e-3); a.add_argument('--noise', type=float, default=.1); a.add_argument('--mix', type=float, default=.2)
    a.add_argument('--seed', type=int, default=0); a.add_argument('--threads', type=int, default=4)
    a.add_argument('--val', action='store_true'); a.add_argument('--log', type=int, default=20)
    a = a.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    z = np.load(a.data); X = z['data'].astype(np.float32); tr, te = z['tr'].astype(int), z['te'].astype(int)
    assert not ((tr > 0) & (te > 0)).any(), 'train/test overlap'
    C = int(max(tr.max(), te.max()))
    if a.val:                                    # hold out ~1/4 of the connected TRAINING regions per class
        te = np.zeros_like(tr)
        for c in range(1, C + 1):
            lab, k = ndimage.label(tr == c, np.ones((3, 3)))
            order, held = np.random.permutation(k) + 1, 0
            for q in order[:max(k - 1, 0)]:
                if held >= .25 * (tr == c).sum(): break
                te[lab == q] = c; held += (lab == q).sum()
        tr = np.where(te > 0, 0, tr)
    H, W, S = X.shape
    X = X.reshape(-1, S); X = ((X - X.mean(0)) / (X.std(0) + 1e-8)).reshape(H, W, S)
    ltr, lte = np.argwhere(tr > 0), np.argwhere(te > 0)
    ytr, yte = tr[tr > 0] - 1, te[te > 0] - 1
    cfg = BASE[a.name]
    if a.model == 'cqa':
        net = SpikeCQA(S, C, a.size, **a.opt); R, bs = a.size // 2, 64
    else:
        spec = importlib.util.spec_from_file_location('MS2GCAN', Path(a.baseline_dir) / 'MS2GCAN.py')
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        net = m.MS2GCAN(T=3, img_size=cfg['size'], num_cls=C, input_dim=S, hidden=cfg['hidden'],
                        gcn_layers=2, K_hop=cfg['K_hop'], use_cupy=False)
        R, bs = cfg['size'] // 2, cfg['bs']
    P = torch.from_numpy(np.pad(X, ((R, R), (R, R), (0, 0)))).permute(2, 0, 1).contiguous()  # zero pad, as authors
    off = torch.arange(2 * R + 1)

    def patches(loc):
        i, j = torch.as_tensor(loc[:, 0]), torch.as_tensor(loc[:, 1])
        return P[:, (i[:, None] + off)[:, :, None], (j[:, None] + off)[:, None, :]].transpose(0, 1)

    def fwd(n, x):
        return n(x.flatten(2).transpose(1, 2))

    n = len(ltr); spe = max(1, n // bs + (n % bs > 1))
    ep = a.epochs or (200 if a.model == 'ms2gcan' else max(1, round(a.steps / spe)))
    Y = torch.as_tensor(ytr); t0 = time.time()
    if a.model == 'cqa':
        opt = torch.optim.AdamW(net.parameters(), 1e-9, weight_decay=0.02)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.maxlr, total_steps=ep * spe, pct_start=0.15)
        ema = copy.deepcopy(net).eval()
    else:                                        # authors' recipe
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep, eta_min=a.lr * .01)
        best = 1e9
    step = 0
    for e in range(ep):
        net.train(); tot = cor = 0
        perm = np.random.permutation(n)
        for b in range(spe):
            idx = perm[b * bs:(b + 1) * bs]; x, y = patches(ltr[idx]), Y[idx]
            if a.model == 'cqa':
                k = random.randrange(4); x = torch.rot90(x, k, (2, 3))
                if random.random() < .5: x = x.flip(3)
                x = x * (1 + a.noise * torch.randn(len(x), 1, 1, 1)) + a.noise * torch.randn(len(x), S, 1, 1)
                lam = float(np.random.beta(a.mix, a.mix)) if a.mix else 1.0; q = torch.randperm(len(x))
                o = fwd(net, lam * x + (1 - lam) * x[q])
                loss = lam * F.cross_entropy(o, y, label_smoothing=.05) + (1 - lam) * F.cross_entropy(o, y[q], label_smoothing=.05)
            else:
                o = fwd(net, x); loss = F.cross_entropy(o, y)
            opt.zero_grad(); loss.backward()
            if a.model == 'cqa': torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step(); step += 1
            if a.model == 'cqa':
                sch.step(); d = min(.995, step / (step + 10))
                with torch.no_grad():
                    for p, r in zip(ema.state_dict().values(), net.state_dict().values()):
                        p.lerp_(r, 1 - d) if p.is_floating_point() else p.copy_(r)
            tot += loss.item(); cor += (o.argmax(1) == y).sum().item()
        if a.model == 'ms2gcan':
            sch.step()
            if tot < best: best, state = tot, copy.deepcopy(net.state_dict())
        if e % a.log == 0 or e == ep - 1:
            print(f'{a.name} {a.model} ep {e+1}/{ep} loss {tot/spe:.4f} acc {cor/n:.4f} {time.time()-t0:.0f}s', flush=True)
    t1 = time.time()
    if a.model == 'cqa': net = ema
    else: net.load_state_dict(state)
    net.eval(); rates = []
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, PLIF): m.register_forward_hook(lambda m, i, o: rates.append(o.mean().item()))
        p = np.concatenate([fwd(net, patches(lte[i:i + 256])).argmax(1).numpy() for i in range(0, len(lte), 256)])
    r = dict(dataset=a.name, model=a.model, seed=a.seed, split='val' if a.val else 'test', n_train=n, n_eval=len(lte),
             **scores(yte, p, C), params=sum(q.numel() for q in net.parameters()), epochs=ep,
             train_s=t1 - t0, eval_s=time.time() - t1, spike_rate=float(np.mean(rates)) if rates else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(r, indent=1))
    print({k: v for k, v in r.items() if k != 'per_class'})


main()
