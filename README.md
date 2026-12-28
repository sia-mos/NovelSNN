# NovelSNN

SpikeCQA, a spiking neural network for hyperspectral image classification, compared with MS2GCAN and five other models on the three scenes MS2GCAN is configured for.

## Results

OA / AA / kappa on test pixels, one seed (0), same split for every model. Train / test pixels: Pavia 91 / 42,685, LongKou 90 / 204,452, Houston 2,832 / 12,197. Best OA in bold.

| Model | Pavia University | WHU-Hi-LongKou | Houston 2013 |
|---|---|---|---|
| SVM | 73.66 / 59.73 / 0.6302 | 81.72 / 75.36 / 0.7695 | 79.04 / 82.02 / 0.7744 |
| HybridSN | 84.85 / 76.58 / 0.7993 | 88.64 / 88.78 / 0.8534 | 83.69 / 85.24 / 0.8229 |
| SSRN | 94.53 / 92.51 / 0.9274 | 94.36 / 91.14 / 0.9267 | 85.18 / 87.73 / 0.8391 |
| SpectralFormer | 72.07 / 63.04 / 0.6241 | 76.12 / 72.73 / 0.7029 | 73.80 / 78.46 / 0.7180 |
| Spiking CNN | 93.02 / 90.12 / 0.9081 | 95.87 / 92.21 / 0.9459 | 86.01 / 88.16 / 0.8493 |
| MS2GCAN | 95.42 / 87.59 / 0.9390 | **97.88 / 97.41 / 0.9723** | **86.49 / 88.74 / 0.8541** |
| **SpikeCQA (ours)** | **98.19 / 96.75 / 0.9760** | 96.35 / 96.92 / 0.9525 | 86.05 / 88.46 / 0.8492 |
| SpikeCQA, labels only | 96.72 / 94.75 / 0.9564 | 96.43 / 95.99 / 0.9535 | 86.05 / 88.46 / 0.8492 |

**SpikeCQA beats MS2GCAN on one scene of three.** It is first of seven models on Pavia and second on LongKou and Houston. On Houston it is level with the plain spiking CNN (4 test pixels apart).

Parameters:

| Model | Pavia University | LongKou | Houston 2013 |
|---|---|---|---|
| HybridSN | 5,121,273 | 5,121,273 | 5,122,047 |
| SSRN | 216,537 | 471,513 | 278,127 |
| SpectralFormer | 106,871 | 117,559 | 109,885 |
| Spiking CNN | 266,569 | 277,257 | 269,967 |
| MS2GCAN | 25,970 | 64,817 | 175,127 |
| **SpikeCQA (ours)** | 39,309 | 60,685 | 45,715 |
| SpikeCQA, all trained networks | 157,236 | 242,740 | 45,715 |

On LongKou most of the gap to MS2GCAN comes from class 4 (90.5% recall against 95.4%). SpikeCQA's mean spike rate is 0.21 to 0.22.

## Read before quoting these numbers

- **One seed.** There is no estimate of variation between seeds, so small gaps such as Houston's are not conclusive.
- **The test sets were used more than once.** Pavia was scored for four versions of our model, LongKou three, Houston two. Settings were chosen on development data (below), but the decision to keep developing was made after seeing test scores. This makes our numbers somewhat optimistic. All versions are in `results/`.
- **Unequal information on Pavia and LongKou.** SpikeCQA self-trains on the unlabelled spectra of the whole scene, test pixels included (transductive). It never receives test labels or test positions. MS2GCAN uses the full scene only for normalisation. Without this step, the average of the three label-only networks in the final run scored 96.72 on Pavia and 96.43 on LongKou (`stages` in the result files), so about half of the Pavia gain remains without it. The final Houston model has no self-training.
- **Pavia split.** MS2GCAN's disjoint Pavia split files could not be found, so this uses its `PU_normal` protocol (0.2% per class, random). Do not compare with papers that use the disjoint split. In random splits, patches around training and test pixels overlap.
- **Unequal tuning.** MS2GCAN ran with its authors' settings (200 epochs). A longer run at a higher learning rate gave lower OA: 95.10 on Pavia, 95.90 on LongKou. It was not tuned further.
- **Re-implemented baselines.** SVM, HybridSN, SSRN and SpectralFormer in `baselines.py` were written from the published descriptions, not the authors' code, and the spiking CNN is a generic design. The networks had two learning rates tried on development data and short training (500 or 1,000 steps). Do not read their scores as those of the original papers.

The full write-up is in [`report/SpikeCQA_report.pdf`](report/SpikeCQA_report.pdf).

## Method

1. Learnable-leak spiking neurons (surrogate gradient, 3 time steps) encode each pixel's spectrum, followed by a spiking 3x3 + 5x5 depthwise block.
2. The centre pixel gathers information from its window over two hops, weighted by spike-code similarity, spectral similarity and distance. These weights use a softmax, and input and readout are real-valued, so the network is not purely spike-driven.
3. Pavia and LongKou: networks with 11, 19 and 27 pixel windows are trained on the labels. Their averaged, smoothed predictions give pseudo-labels for one final 19 pixel network, whose output is smoothed once over similar neighbouring pixels.
4. Houston: one 27 pixel network trained on the labels only.

Settings were chosen on two Salinas splits, Indian Pines, and held-out regions of the Houston *training* set.

## Run

Needs PyTorch, SciPy and scikit-learn; SpikingJelly is also required, and the MS2GCAN baseline needs its own source folder.

```bash
python prepare.py RAW_DIR DATA_DIR PU
```

```bash
python run.py --data DATA_DIR/PU.npz --name PU --model cqa --out results/PU_spikecqa.json
```

```bash
python run.py --data DATA_DIR/PU.npz --name PU --model ms2gcan --baseline-dir MS2GCAN-main --out results/PU_ms2gcan.json
```

Other models: `--model svm`, `hybridsn`, `ssrn`, `spectralformer` or `spikingcnn`, with `--lr` and `--steps` (values used are in each result file).

Scene names are `PU`, `WHLK` and `HU`. `prepare.py` expects `PaviaU.mat` and `PaviaU_gt.mat`; `LK.bsq` and `LK_WHU-Hi-LongKou_gt.bsq`; or `dfc2013.mat`. Do not use more threads than CPU cores.

## Data credits

Data files are not included. Houston 2013: IEEE GRSS Data Fusion Contest 2013, University of Houston and NCALM; it may not be redistributed. WHU-Hi-LongKou: Wuhan University, academic use only. Pavia University: University of Pavia.
