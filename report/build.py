"""Builds report/SpikeCQA_report.pdf from results/*.json. Needs matplotlib and Playwright's Chromium."""
import io, json, subprocess
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent.parent
R = lambda f: json.load(open(root / 'results' / f'{f}.json'))
SC = ['PU', 'WHLK', 'HU']; NAME = dict(PU='Pavia University', WHLK='WHU-Hi-LongKou', HU='Houston 2013')
NTE = dict(PU=42685, WHLK=204452, HU=12197); NTR = dict(PU=91, WHLK=90, HU=2832)
ms, sp = {n: R(n + '_ms2gcan') for n in SC}, {n: R(n + '_spikecqa') for n in SC}
MOD = [('svm', 'SVM'), ('hybridsn', 'HybridSN'), ('ssrn', 'SSRN'), ('spectralformer', 'SpectralFormer'), ('spikingcnn', 'Spiking CNN'), ('ms2gcan', 'MS2GCAN'), ('spikecqa', 'SpikeCQA (ours)')]
A = {n: {m: R(f'{n}_{m}') for m, _ in MOD} for n in SC}
CL = dict(PU='Asphalt,Meadows,Gravel,Trees,Metal sheets,Bare soil,Bitumen,Bricks,Shadows'.split(','),
          WHLK='Corn,Cotton,Sesame,Broad-leaf soybean,Narrow-leaf soybean,Rice,Water,Roads and houses,Mixed weed'.split(','),
          HU='Healthy grass,Stressed grass,Synthetic grass,Trees,Soil,Water,Residential,Commercial,Road,Highway,Railway,Parking lot 1,Parking lot 2,Tennis court,Running track'.split(','))
TEC = dict(PU=[6617, 18611, 2094, 3057, 1342, 5018, 1327, 3674, 945], WHLK=[34501, 8364, 3021, 63202, 4141, 11844, 67046, 7114, 5219],
           HU=[1053, 1064, 505, 1056, 1056, 143, 1072, 1053, 1059, 1036, 1054, 1041, 285, 247, 473])
TRC = dict(PU=[14, 38, 5, 7, 3, 11, 3, 8, 2], WHLK=[10] * 9, HU=[198, 190, 192, 188, 186, 182, 196, 191, 193, 191, 181, 192, 184, 181, 187])
for n in SC: assert sum(TEC[n]) == NTE[n] and sum(TRC[n]) == NTR[n] == sp[n]['n_train'] and len(CL[n]) == len(TEC[n])
p = lambda x: f'{100 * x:.2f}'
BLUE, ORANGE, INK, MUTE, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTE, 'xtick.color': MUTE, 'ytick.color': INK, 'svg.fonttype': 'path'})


def svg(f):
    b = io.StringIO(); f.savefig(b, format='svg', bbox_inches='tight'); plt.close(f); s = b.getvalue(); return s[s.index('<svg'):]


def fig_scores():
    f, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True)
    for a, n in zip(ax, SC):
        for i, (m, _) in enumerate(MOD):
            v = 100 * A[n][m]['OA']; c = {'spikecqa': BLUE, 'ms2gcan': ORANGE}.get(m, '#8a8a8a')
            a.plot([70, v], [i, i], color='#dcdcdc', lw=1.5, zorder=1); a.scatter(v, i, s=48, color=c, zorder=3, edgecolor='white', linewidth=1)
            a.annotate(f'{v:.2f}', (v, i), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8, fontweight='bold' if m == 'spikecqa' else 'normal')
        a.set_title(NAME[n], loc='left', fontsize=9); a.set_xlim(70, 105); a.set_xticks([70, 80, 90, 100]); a.set_ylim(6.6, -.6); a.grid(axis='x', color=GRID, lw=.6); a.set_axisbelow(True)
        a.spines[:].set_visible(False); a.tick_params(length=0)
    ax[0].set_yticks(range(7), [l for _, l in MOD]); f.tight_layout(); return svg(f)


def fig_classes():
    f, ax = plt.subplots(1, 3, figsize=(7.2, 3.5))
    for a, n in zip(ax, SC):
        d = [100 * (y - x) for x, y in zip(ms[n]['per_class'], sp[n]['per_class'])]
        a.barh(range(len(d)), d, height=.6, color=[BLUE if v >= 0 else ORANGE for v in d])
        for i, v in enumerate(d): a.annotate(f'{v:+.1f}' if abs(v) >= .05 else '0.0', (v, i), xytext=(3 if v >= 0 else -3, 0), textcoords='offset points', ha='left' if v >= 0 else 'right', va='center', fontsize=7)
        a.set_yticks(range(len(d)), CL[n], fontsize=7.5); a.set_ylim(len(d) - .4, -.6); a.axvline(0, color='#999', lw=.8)
        m = max(map(abs, d)); a.set_xlim(min(d) - .45 * m, max(d) + .4 * m); a.set_title(NAME[n], loc='left', fontsize=9); a.spines[:].set_visible(False); a.tick_params(length=0, labelsize=7.5)
    f.tight_layout(); return svg(f)


def boxes(items, w=680, h=62):
    bw, gap = (w - 18 * (len(items) - 1)) / len(items), 18; o = [f'<svg viewBox="0 0 {w} {h}" width="100%" font-family="Liberation Sans" text-anchor="middle">']
    for i, (t, s, c) in enumerate(items):
        x = i * (bw + gap); o.append(f'<rect x="{x+.5}" y=".5" width="{bw-1}" height="{h-1}" rx="4" fill="{"#e8f1fc" if c else "#f4f4f4"}" stroke="{"#257de0" if c else "#aaa"}"/>')
        o.append(f'<text x="{x+bw/2}" y="18" font-size="10.5" font-weight="bold">{t}</text>')
        for j, l in enumerate(s.split('|')): o.append(f'<text x="{x+bw/2}" y="{33+12*j}" font-size="9" fill="#444">{l}</text>')
        if i: o.append(f'<path d="M{x-gap+3} {h/2}h{gap-8}m-4 -4l4 4l-4 4" fill="none" stroke="#555" stroke-width="1.3"/>')
    return ''.join(o) + '</svg>'


def table(head, rows, cls=''):
    return f'<table class="{cls}"><thead><tr>' + ''.join(f'<th>{x}</th>' for x in head) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in r) + '</tr>' for r in rows) + '</tbody></table>'


def bold(vals, f):
    t = [f(v) for v in vals]; m = f(max(vals)); return [f'<b>{x}</b>' if x == m and t.count(m) < len(t) else x for x in t]


def T_scores():
    cols = [bold([A[n][m][k] for m, _ in MOD], (lambda x: f'{x:.4f}') if k == 'kappa' else p) for n in SC for k in ('OA', 'AA', 'kappa')]
    lab = [p(sp[n]['stages'][k][q]) if q != 'kappa' else f"{sp[n]['stages'][k][q]:.4f}" for n, k in (('PU', 'teachers'), ('WHLK', 'teachers'), ('HU', 'teacher27')) for q in ('OA', 'AA', 'kappa')]
    rows = [[l, *[c[i] for c in cols]] for i, (_, l) in enumerate(MOD)] + [['SpikeCQA, labels only', *lab]]
    return '<table><thead><tr><th rowspan=2>Model</th>' + ''.join(f'<th colspan=3>{NAME[n]}</th>' for n in SC) + '</tr><tr>' + '<th>OA</th><th>AA</th><th>Kappa</th>' * 3 + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in q) + '</tr>' for q in rows) + '</tbody></table>'


T_main = T_scores()
gap = {n: 100 * (sp[n]['OA'] - ms[n]['OA']) for n in SC}
soy = (ms['WHLK']['per_class'][3] - sp['WHLK']['per_class'][3]) * TEC['WHLK'][3] / NTE['WHLK'] * 100
hu_px = round((ms['HU']['OA'] - sp['HU']['OA']) * NTE['HU'])
st = {n: sp[n]['stages'] for n in SC}
STN = [('teacher11', 'Supervised, 11-pixel window'), ('teacher19', 'Supervised, 19-pixel window'), ('teacher27', 'Supervised, 27-pixel window'), ('teachers', 'Mean of the three'), ('teachers+smooth', 'Mean of the three, smoothed'), ('student', 'Final network'), ('student+smooth', 'Final network, smoothed (reported)')]
T_stage = table(['Stage', 'Uses unlabelled pixels', 'Pavia OA', 'Pavia AA', 'LongKou OA', 'LongKou AA'], [[t, 'no' if i < 4 else 'yes', *[p(st[n][k][m]) for n in ('PU', 'WHLK') for m in ('OA', 'AA')]] for i, (k, t) in enumerate(STN)])
V = [('1. Convolutional spiking network', 'PU_ds3_v1_failed', None, None), ('2. SpikeCQA, labels only', 'PU_spikecqa_v2_inductive', 'WHLK_spikecqa_v2_inductive', None),
     ('3. One teacher, self-training', 'PU_spikecqa_v3_single', 'WHLK_spikecqa_v3_single', 'HU_spikecqa_v3_single'), ('4. Final version', 'PU_spikecqa', 'WHLK_spikecqa', 'HU_spikecqa')]
T_ver = table(['Version', 'Pavia OA', 'LongKou OA', 'Houston OA'], [[v[0], *[p(R(f)['OA']) if f else 'not run' for f in v[1:]]] for v in V] + [['MS2GCAN, for reference', *[p(ms[n]['OA']) for n in SC]]])
T_cost = table(['Model', *[NAME[n] for n in SC]], [[l, *[f"{A[n][m]['params']:,}" for n in SC]] for m, l in MOD[1:]] + [['SpikeCQA, all trained networks', *[f"{sp[n]['params_trained']:,}" for n in SC]], ['SpikeCQA mean spike rate', *[f"{sp[n]['spike_rate']:.3f}" for n in SC]]])
T_cls = {n: table(['Class', 'Train', 'Test', 'SVM', 'HybridSN', 'SSRN', 'SpectralFormer', 'Spiking CNN', 'MS2GCAN', 'SpikeCQA'], [[f'{i+1}. {c}', TRC[n][i], f'{TEC[n][i]:,}', *bold([A[n][m]['per_class'][i] for m, _ in MOD], lambda x: f'{100*x:.1f}')] for i, c in enumerate(CL[n])], 'cls') for n in SC}
tie = round((A['HU']['spikecqa']['OA'] - A['HU']['spikingcnn']['OA']) * NTE['HU'])
for n, rank in zip(SC, (1, 2, 2)): assert sorted((-A[n][m]['OA'], m) for m, _ in MOD)[rank - 1][1] == 'spikecqa'
assert sp['PU']['stages']['teachers']['OA'] > max(A['PU'][m]['OA'] for m, _ in MOD[:-1]) and sp['WHLK']['stages']['teachers']['OA'] > max(A['WHLK'][m]['OA'] for m, _ in MOD[:5])
lp, lw = R('PU_ms2gcan_long'), R('WHLK_ms2gcan_long')

CSS = '''@page{size:A4;margin:20mm 20mm 20mm}*{box-sizing:border-box}body{font:10.5pt/1.45 "Liberation Serif",serif;color:#191919;margin:0}
h1,h2,h3,.sans,table,figcaption{font-family:"Liberation Sans",sans-serif}h1{font-size:21pt;line-height:1.2;margin:0 0 6pt}h2{font-size:14pt;margin:20pt 0 6pt;break-after:avoid}h3{font-size:11pt;margin:12pt 0 4pt;break-after:avoid}
p{margin:0 0 7pt}ul,ol{margin:0 0 7pt;padding-left:18pt}li{margin-bottom:3pt}table{border-collapse:collapse;width:100%;font-size:8.3pt;margin:3pt 0 10pt;line-height:1.3;break-inside:avoid}
th{border-bottom:1px solid #191919;text-align:right;padding:3pt 5pt;vertical-align:bottom}td{border-bottom:.5px solid #ddd;text-align:right;padding:3pt 5pt}th:first-child,td:first-child{text-align:left;white-space:nowrap}.l td,.l th{text-align:left;vertical-align:top}
.cls{font-size:7.6pt}.cls td,.cls th{padding:2.4pt 4pt}.cap,figcaption{font:8.5pt/1.35 "Liberation Sans";color:#444;margin:8pt 0 3pt;break-after:avoid}figure{margin:8pt 0 10pt;break-inside:avoid}figcaption{margin:5pt 0 0}figure svg{max-width:100%;height:auto}
.eq{text-align:center;margin:5pt 0 9pt;font-style:italic;font-size:11pt}.eq span{font-style:normal}code,pre{font:8.6pt/1.4 "Liberation Mono"}pre{background:#f4f4f4;padding:6pt 8pt;margin:3pt 0 8pt;white-space:pre-wrap;break-inside:avoid}
.meta{margin:10pt 0 16pt;border-top:1px solid #191919;border-bottom:.5px solid #bbb;padding:7pt 0}.meta div{display:flex;margin:4pt 0}.meta b{width:95pt;font-weight:normal;color:#555}.meta i{flex:1;border-bottom:.5px solid #999}'''

H = f'''<!DOCTYPE html><html lang=en><meta charset=utf-8><title>SpikeCQA: a spiking neural network for hyperspectral image classification</title><style>{CSS}</style><body>
<h1>SpikeCQA: a spiking neural network for hyperspectral image classification</h1><p class=sans style="color:#555">Project report: design, experiments and comparison with six other models</p>
<div class="meta sans"><div><b>Submitted by</b><i></i></div><div><b>Supervisor</b><i></i></div><div><b>Department</b><i></i></div><div><b>Date</b><i></i></div></div>

<h2 style="margin-top:0">Summary</h2>
<p>We designed SpikeCQA, a spiking neural network that labels each pixel of a hyperspectral image. The aim was to beat MS2GCAN, an existing spiking graph network, on the three scenes it is configured for. We also compared it with five other models. <b>SpikeCQA beats MS2GCAN on one scene of three, and has the best or second-best overall accuracy of the seven models on every scene.</b></p>
<ul><li><b>Pavia University: first.</b> {p(sp['PU']['OA'])}% overall accuracy; MS2GCAN is second with {p(ms['PU']['OA'])}%.</li>
<li><b>WHU-Hi-LongKou: second.</b> {p(sp['WHLK']['OA'])}%, behind MS2GCAN with {p(ms['WHLK']['OA'])}%.</li>
<li><b>Houston 2013: second, but nearly tied.</b> {p(sp['HU']['OA'])}%, against {p(ms['HU']['OA'])}% for MS2GCAN and {p(A['HU']['spikingcnn']['OA'])}% for a plain spiking CNN.</li></ul>
<p>All results come from one random seed, and the test sets were scored for more than one version of our model. Section 6 explains how these points limit the conclusions.</p>

<h2>1. Introduction</h2>
<p>A hyperspectral image records a full spectrum, often more than 100 wavelength bands, at every pixel. The task is to assign each pixel a land-cover class such as asphalt, water or soybean. Two things make it hard: labelled pixels are expensive to collect, so training sets can be tiny, and different materials can have very similar spectra.</p>
<p>Spiking neural networks pass binary events between neurons instead of real numbers. On suitable neuromorphic hardware this can save energy, because work is needed only when a neuron fires. The research question here is whether a spiking network designed around the pixel being classified can be more accurate than MS2GCAN.</p>
<h3>The baseline: MS2GCAN</h3>
<p>MS2GCAN [1] takes a square patch around each pixel. Spiking layers encode the spectra, and convolutions at several scales add spatial context. It then builds a graph joining every pixel in the patch to every other, weighted by Pearson correlation, runs two graph convolution layers, and classifies the centre pixel from its multi-hop neighbourhood. We ran the authors' own model file with their settings for each scene.</p>

<h3>Other comparison models</h3>
<p>We added five models that cover the main families of methods:</p>
<ul><li><b>SVM</b> [7]: a support vector machine with an RBF kernel, using only the pixel's own spectrum.</li><li><b>HybridSN</b> [8]: 3D followed by 2D convolutions on 30 principal components.</li><li><b>SSRN</b> [9]: residual 3D convolutions, first over the spectrum and then over space.</li><li><b>SpectralFormer</b> [10]: a transformer that treats groups of neighbouring bands as a sequence.</li><li><b>Spiking CNN</b>: a plain convolutional spiking network of our own, as a second spiking baseline.</li></ul>
<p>We wrote these ourselves from the published descriptions; they are not the authors' code. MS2GCAN is the only baseline run from its original model file.</p>

<h2>2. Proposed model</h2>
<p>MS2GCAN compares all pairs of pixels in a patch, yet only the centre pixel is classified. SpikeCQA (Spiking Centre-Query Aggregation) compares pixels only with a query that starts at the centre. For a patch of <i>L</i> pixels, that is <i>L</i> comparisons per step instead of <i>L</i><sup>2</sup>.</p>
<figure>{boxes([('Input patch','19 × 19 or|27 × 27 pixels',0),('Spectral encoder','2 linear layers,|spiking neurons',1),('Spatial block','3 × 3 and 5 × 5|depthwise, spiking',1),('Centre query','2 hops over|the window',0),('Spiking layer','centre + 2 hops',1),('Classifier','linear, averaged|over 3 time steps',0)])}<figcaption>Figure 1. SpikeCQA. Blue stages end in spiking neurons; grey stages use real-valued operations.</figcaption></figure>
<h3>2.1 Spiking neurons</h3><p>Each neuron keeps a membrane potential <i>v</i> that leaks over time and fires when it reaches 1:</p>
<div class=eq>v<sub>t</sub> = <span>σ</span>(w) v<sub>t−1</sub> + x<sub>t</sub> &nbsp;&nbsp;&nbsp; s<sub>t</sub> = 1 <span>if</span> v<sub>t</sub> ≥ 1<span>, else</span> 0 &nbsp;&nbsp;&nbsp; v<sub>t</sub> ← v<sub>t</sub> − s<sub>t</sub></div>
<p>The leak <i>σ</i>(<i>w</i>) is learned for each channel, following the idea of learnable membrane time constants [2]. Firing has no useful gradient, so training replaces it with the smooth surrogate 1 / (1 + (<i>πu</i>)<sup>2</sup>), where <i>u</i> is the distance from the threshold [3]. The network runs for 3 time steps.</p>
<h3>2.2 Encoder and spatial block</h3><p>Two linear layers with 128 and 64 channels turn each spectrum into spike trains. A learned gain per time step and channel makes the steps differ. Depthwise 3 × 3 and 5 × 5 convolutions then add local structure through a residual connection.</p>
<h3>2.3 Centre-query aggregation</h3><p>Each window pixel <i>j</i> has two unit-length descriptors: a spike code <i>c<sub>j</sub></i> (its firing rates, centred) and a spectral code <i>z<sub>j</sub></i> (its centred input spectrum). The queries <i>q</i> and <i>r</i> start as the centre pixel's codes. Pixel <i>j</i> receives weight</p>
<div class=eq>w<sub>j</sub> = <span>softmax</span><sub>j</sub> [ e<sup>τ</sup> (q·c<sub>j</sub> + r·z<sub>j</sub>) − e<sup>δ</sup> d<sub>j</sub><sup>2</sup> ]</div>
<p>where <i>d<sub>j</sub></i> is the distance to the centre, and <i>τ</i> and <i>δ</i> are learned. At the start, <i>r·z<sub>j</sub></i> is the Pearson correlation of the two spectra. The weighted sum of spikes is the hop's output. The queries are then updated with the weighted codes, and a second hop is run. The centre and both hop outputs feed a last spiking layer and a linear classifier.</p>
<p>These weights and the smoothing step in Section 3 are real-valued, so SpikeCQA is a spiking network with non-spiking parts, not a purely spike-driven one. MS2GCAN also has real-valued parts, including its graph weights and gates.</p>

<h2>3. Training</h2>
<p>Pavia and LongKou have about 90 labelled pixels each, so we add self-training: predictions on unlabelled pixels become extra training labels. Houston has 2,832 labelled pixels and uses labels only.</p>
<figure>{boxes([('Train 3 networks','labels only; windows|of 11, 19, 27 pixels',1),('Predict scene','average the three|probabilities',0),('Smooth','average over similar|nearby pixels',0),('Pseudo-labels','most confident half|of each class',0),('Final network','labels + pseudo-labels;|19-pixel window',1),('Smooth','same filter,|gives the output',0)],h=60)}<figcaption>Figure 2. Training on Pavia University and LongKou. Blue stages train a SpikeCQA network. For Houston, one network with a 27-pixel window is trained on labels only and used directly.</figcaption></figure>
<p>The smoothing filter averages class probabilities over a 9 × 9 window. Neighbours count more when they are close and have similar spectra, measured on the first 10 principal components.</p>
<p class=cap>Table 1. Training settings for SpikeCQA.</p>
{table(['Setting','Pavia University and LongKou','Houston 2013'],[['Networks trained','3 supervised + 1 final','1'],['Training steps','300 each, then 400 for the final network','800'],['Labelled pixels per step','64, plus 64 pseudo-labelled for the final network','64'],['Optimiser','AdamW, weight decay 0.02, one-cycle schedule, peak rate 0.003','same'],['Regularisation','dropout 0.2, label smoothing 0.05, averaged weights','same, plus mixup 0.2'],['Augmentation','rotations, flips, spectral noise 0.03','rotations, flips, spectral noise 0.1']],'l')}

<h2>4. Experimental setup</h2>
<p class=cap>Table 2. Benchmark scenes. All models use the same training and test pixels.</p>
{table(['Scene','Size','Bands','Classes','Train','Test','Split'],[['Pavia University','610 × 340','103','9','91','42,685','random, 0.2% per class, rounded up'],['WHU-Hi-LongKou [5]','550 × 400','270','9','90','204,452','random, 10 per class'],['Houston 2013 [6]','349 × 1905','144','15','2,832','12,197','official contest split']])}
<p><b>Pavia split.</b> MS2GCAN's code also refers to a spatially separate split of Pavia. We could not find those files, so we used the random protocol in the same code (<code>PU_normal</code>). Our Pavia numbers should not be compared with papers that use the separate split.</p>
<p><b>Measures.</b> Overall accuracy (OA) is the share of test pixels labelled correctly. Average accuracy (AA) is the mean of the per-class accuracies, so small classes count as much as large ones. Kappa is agreement corrected for chance.</p>
<p><b>Choosing settings.</b> Settings were selected on data outside the three test sets: two splits of the Salinas scene, one of Indian Pines, and regions held out from the Houston <i>training</i> pixels.</p>
<p><b>MS2GCAN settings.</b> MS2GCAN was trained for 200 epochs with the authors' settings. We also gave it a longer run with a higher learning rate on two scenes. OA was lower ({p(lp['OA'])}% on Pavia, {p(lw['OA'])}% on LongKou), so we report the authors' settings.</p>
<p><b>Settings of the other models.</b> The four added networks share one procedure: Adam, cosine schedule, batches of 64, rotations and flips, 500 steps on Pavia and LongKou and 1,000 on Houston. For each we tried learning rates of 0.001 and 0.0003 on the development data and kept the better one by the mean of OA and AA. The SVM was tuned by 5-fold cross-validation on the training pixels. Each was scored once per test set.</p>
<p class=cap>Table 3. Chosen settings of the added models.</p>
{table(['Model','Input window','Rate, Pavia and LongKou','Rate, Houston'],[['SVM','1 × 1','not applicable','not applicable'],['HybridSN','25 × 25','0.0003','0.0003'],['SSRN','7 × 7','0.0003','0.001'],['SpectralFormer','7 × 7','0.001','0.001'],['Spiking CNN','19 × 19','0.001','0.001']])}
<p><b>Environment.</b> Seed 0; 4 CPU cores, no GPU; Python 3.13, PyTorch 2.16. MS2GCAN and the spiking CNN use SpikingJelly 2.1 [4].</p>

<h2>5. Results</h2>
<p class=cap>Table 4. Test results, one seed. OA and AA in %. The best of the seven models is bold. The last row is our model without unlabelled pixels.</p>{T_main}
<figure>{fig_scores()}<figcaption>Figure 3. Overall test accuracy (%). Blue: ours. Orange: MS2GCAN. The axis starts at 70%.</figcaption></figure>
<ul><li><b>MS2GCAN is the strongest competitor.</b> It has the highest OA of the six other models on every scene, and the highest of all seven on two.</li>
<li><b>Few labels, labels only.</b> Without unlabelled pixels, SpikeCQA scores {p(st['PU']['teachers']['OA'])}% on Pavia and {p(st['WHLK']['teachers']['OA'])}% on LongKou. Its rank does not change: first on Pavia, second on LongKou.</li>
<li><b>The plain spiking CNN is a strong baseline.</b> On Houston it is {tie} test pixels behind SpikeCQA, and its kappa is marginally higher, so there is no real difference. There, our design's advantage is size: {sp['HU']['params']:,} parameters against {A['HU']['spikingcnn']['params']:,}.</li>
<li><b>SpectralFormer and the SVM are weakest.</b> The SVM uses no spatial information. Transformers usually need more labels and longer training than we gave, so the SpectralFormer score is not its best possible result.</li></ul>
<h3>5.1 Where SpikeCQA and MS2GCAN differ</h3>
<figure>{fig_classes()}<figcaption>Figure 4. Difference in per-class accuracy, SpikeCQA minus MS2GCAN, in percentage points. Blue: SpikeCQA is better. Orange: MS2GCAN is better. Each panel has its own scale.</figcaption></figure>
<ul><li><b>Pavia University.</b> The gain is largest in small classes. Bitumen, with 3 training pixels, rises from {100*ms['PU']['per_class'][6]:.1f}% to {100*sp['PU']['per_class'][6]:.1f}%, and shadows, with 2, from {100*ms['PU']['per_class'][8]:.1f}% to {100*sp['PU']['per_class'][8]:.1f}%. Gravel stays weak for both models, at about 81%.</li>
<li><b>LongKou.</b> Broad-leaf soybean falls from {100*ms['WHLK']['per_class'][3]:.1f}% to {100*sp['WHLK']['per_class'][3]:.1f}%. It covers 31% of the test pixels, so this alone costs {soy:.2f} points of OA; the total gap is {-gap['WHLK']:.2f} points.</li>
<li><b>Houston.</b> The {-gap['HU']:.2f}-point gap is {hu_px} test pixels. SpikeCQA loses on road and residential and gains on commercial and trees.</li></ul>
<h3>5.2 Effect of each training stage</h3>
<p class=cap>Table 5. Test accuracy (%) of each stage of the final Pavia and LongKou runs. The reported stage was fixed beforehand from development data.</p>{T_stage}
<p>On Pavia, two of the three networks trained on labels alone already exceed MS2GCAN's {p(ms['PU']['OA'])}% OA, and so does their average ({p(st['PU']['teachers']['OA'])}%). Self-training and smoothing add {100*(sp['PU']['OA']-st['PU']['teachers']['OA']):.2f} points. On LongKou, self-training does not improve OA, and no stage reaches MS2GCAN.</p>
<h3>5.3 Size and spiking activity</h3><p class=cap>Table 6. Number of parameters. SpikeCQA uses one network for the final prediction; the extra row counts every network trained. The spike rate is the share of neurons firing per time step, measured on training patches.</p>{T_cost}
<p>SpikeCQA is the smallest network on LongKou and Houston. On Pavia only MS2GCAN is smaller. We did not measure energy use, and we did not record the spike rates of the other spiking models, so we make no claim about energy savings.</p>
<h3>5.4 Development history</h3><p class=cap>Table 7. Test OA (%) of every version we scored on the benchmark scenes.</p>{T_ver}
<p>The first design, a general convolutional spiking network, was far behind MS2GCAN and led to the centre-query design. The most useful change on development data was making the attention broader at the start of training (<i>τ</i> = 0 instead of 2). With other settings equal, it raised OA from 84.2% to 93.4% on Salinas and from 86.4% to 93.3% on Indian Pines.</p>
<p class=cap>Table 8. Development OA (%). These scores guided the design and are not benchmark results.</p>
{table(['Model','Salinas split 1','Salinas split 2','Indian Pines','Houston held-out'],[['SVM','80.60','not run','68.60','78.84'],['HybridSN','91.50','not run','90.15','79.64'],['SSRN','92.10','not run','92.38','88.16'],['SpectralFormer','71.67','not run','53.97','75.43'],['Spiking CNN','92.30','not run','93.75','85.86'],['MS2GCAN','87.80','not run','89.75','87.16'],['SpikeCQA, final network, smoothed','94.90','<b>94.24</b>','<b>96.13</b>','88.16'],['SpikeCQA, three networks, smoothed','<b>95.15</b>','94.07','94.87','88.26'],['SpikeCQA, one 27-pixel network, labels only','94.83','93.94','93.33','<b>91.68</b>']])}
<p>MS2GCAN's Houston development run used 40 epochs, not 200. The Houston check had only 997 pixels, and its 4.5-point lead for SpikeCQA did not carry over to the test set.</p>

<h2>6. Limitations</h2>
<ul><li><b>One seed.</b> We cannot say how much the results vary between runs. On Pavia and LongKou the choice of about 90 training pixels may matter a lot, and Houston's small gap could go either way.</li>
<li><b>Repeated use of the test sets.</b> Pavia was scored for four versions of our model, LongKou for three and Houston for two (Table 7). Settings came from development data, but we continued developing after seeing test scores, so our results are somewhat optimistic.</li>
<li><b>Unequal information.</b> On Pavia and LongKou, SpikeCQA learns from the unlabelled spectra of the whole scene, including test pixels. It never receives test labels or which pixels are test pixels. The other models use the full scene only to normalise the data or, for HybridSN, to compute principal components. The last row of Table 4 shows our model without this advantage.</li>
<li><b>Random splits.</b> On Pavia and LongKou, training and test pixels can be neighbours, so their patches overlap. This tends to raise accuracy for every model that uses patches.</li>
<li><b>Unequal tuning.</b> We put far more effort into our own model than into the others. The four added networks had two learning rates tried and fairly short training.</li><li><b>Re-implemented baselines.</b> The added models are our versions of published designs. Their scores here should not be read as the scores of the original papers.</li></ul>

<h2>7. Conclusion and next steps</h2>
<p>SpikeCQA is clearly more accurate than MS2GCAN in our single Pavia University run, especially on classes with very few labels. It is less accurate on LongKou and about level on Houston, with roughly a quarter of the parameters there. Against the five other models it has the highest OA on every scene, although its lead over a plain spiking CNN on Houston is negligible. The aim of beating MS2GCAN on every scene was not met.</p>
<p>We suggest these next steps, in order:</p>
<ol><li>Repeat all models over at least five, preferably ten, seeds and splits, and report means and standard deviations.</li><li>Give MS2GCAN and the spiking CNN the same self-training and smoothing, to separate the effect of the network from that of the training procedure.</li><li>Test on a scene not used so far, once, with all settings fixed.</li><li>Study the soybean errors on LongKou.</li><li>Measure operation counts and spike rates for all spiking models before making any energy claim.</li></ol>

<h2>References</h2><ol style="font-size:9pt">
<li>MS2GCAN source code. github.com/fwx0314/MS2GCAN.</li>
<li>W. Fang et al. Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks. ICCV, 2021.</li>
<li>E. O. Neftci, H. Mostafa, F. Zenke. Surrogate Gradient Learning in Spiking Neural Networks. IEEE Signal Processing Magazine, 2019.</li>
<li>W. Fang et al. SpikingJelly: An open-source machine learning infrastructure platform for spike-based intelligence. Science Advances, 2023.</li>
<li>Y. Zhong et al. WHU-Hi: UAV-borne hyperspectral with high spatial resolution (H<sup>2</sup>) benchmark datasets and classifier for precise crop identification based on deep convolutional neural network with CRF. Remote Sensing of Environment, 2020.</li>
<li>C. Debes et al. Hyperspectral and LiDAR Data Fusion: Outcome of the 2013 GRSS Data Fusion Contest. IEEE JSTARS, 2014.</li>
<li>F. Melgani, L. Bruzzone. Classification of Hyperspectral Remote Sensing Images With Support Vector Machines. IEEE TGRS, 2004.</li>
<li>S. K. Roy et al. HybridSN: Exploring 3-D–2-D CNN Feature Hierarchy for Hyperspectral Image Classification. IEEE GRSL, 2020.</li>
<li>Z. Zhong et al. Spectral–Spatial Residual Network for Hyperspectral Image Classification: A 3-D Deep Learning Framework. IEEE TGRS, 2018.</li>
<li>D. Hong et al. SpectralFormer: Rethinking Hyperspectral Image Classification With Transformers. IEEE TGRS, 2022.</li></ol>
<p style="font-size:9pt"><b>Data credits.</b> Houston 2013: IEEE GRSS Data Fusion Contest 2013, University of Houston and NCALM. LongKou: Wuhan University, for academic use. Pavia University: University of Pavia.</p>
<p style="font-size:9pt"><b>Use of AI tools.</b> The code, experiments and this report were produced with Claude Code, an AI coding assistant.</p>

<h2>Appendix A. Per-class accuracy</h2><p>Share of each class's test pixels labelled correctly (%). The best value is bold.</p>
{''.join(f'<h3>{NAME[n]}</h3>' + T_cls[n] for n in SC)}
<h2>Appendix B. Reproducing the results</h2><p>The code is in the NovelSNN repository, branch <code>claude/adoring-clarke-mebarv</code>. Data files must be downloaded separately. The commands below are for Pavia; use <code>WHLK</code> or <code>HU</code> for the other scenes.</p>
<pre>python prepare.py RAW_DIR DATA_DIR PU
python run.py --data DATA_DIR/PU.npz --name PU --model cqa --out PU_spikecqa.json
python run.py --data DATA_DIR/PU.npz --name PU --model ms2gcan \\
    --baseline-dir MS2GCAN-main --out PU_ms2gcan.json
python run.py --data DATA_DIR/PU.npz --name PU --model ssrn --lr 3e-4 --steps 500 \\
    --out PU_ssrn.json</pre>
<p>The other values of <code>--model</code> are <code>svm</code>, <code>hybridsn</code>, <code>spectralformer</code> and <code>spikingcnn</code>.</p>
{table(['File','Contents'],[['model.py','SpikeCQA network'],['selftrain.py','training, whole-scene prediction, smoothing, self-training'],['baselines.py','the five added comparison models'],['run.py','trains and tests any model on one scene'],['prepare.py','turns the raw downloads into fixed splits'],['results/','every result, including earlier versions and development scores'],['report/build.py','rebuilds this report from the results']],'l')}
</body></html>'''
out = root / 'report'; tmp = out / '_report.html'; tmp.write_text(H)
js = f'''const {{chromium}}=require('playwright');(async()=>{{const b=await chromium.launch();const g=await b.newPage();await g.goto('file://{tmp}');
await g.pdf({{path:'{out}/SpikeCQA_report.pdf',preferCSSPageSize:true,printBackground:true,tagged:true,displayHeaderFooter:true,headerTemplate:'<span></span>',footerTemplate:'<div style="font:8px Liberation Sans;color:#666;width:100%;text-align:center"><span class=pageNumber></span> / <span class=totalPages></span></div>'}});await b.close()}})()'''
subprocess.run(['node', '-e', js], check=True); tmp.unlink()
