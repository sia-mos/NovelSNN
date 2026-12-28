# NovelSNN

SpikeCQA, a spiking neural network for hyperspectral image classification, compared with MS2GCAN on the three scenes MS2GCAN is configured for.

## Results

Test pixels, one seed (0), same train/test split for both models.

| Scene | Train / test pixels | MS2GCAN OA / AA / kappa | SpikeCQA OA / AA / kappa | Higher OA |
|---|---|---|---|---|
| Pavia University | 91 / 42,685 | 95.42 / 87.59 / 0.9390 | **98.19 / 96.75 / 0.9760** | SpikeCQA, +2.77 |
| WHU-Hi-LongKou | 90 / 204,452 | **97.88 / 97.41 / 0.9723** | 96.35 / 96.92 / 0.9525 | MS2GCAN, +1.53 |
| Houston 2013 | 2,832 / 12,197 | **86.49 / 88.74 / 0.8541** | 86.05 / 88.46 / 0.8492 | MS2GCAN, +0.44 |

**SpikeCQA beats MS2GCAN on one scene of three.**

| Scene | MS2GCAN parameters | SpikeCQA parameters at inference | trained in total | SpikeCQA mean spike rate |
|---|---|---|---|---|
| Pavia University | 25,970 | 39,309 | 157,236 | 0.205 |
| LongKou | 64,817 | 60,685 | 242,740 | 0.221 |
| Houston 2013 | 175,127 | 45,715 | 45,715 | 0.205 |

On LongKou most of the gap comes from class 4 (90.5% recall against 95.4%).

## Read before quoting these numbers

- **One seed.** There is no estimate of variation between seeds, so small gaps such as Houston's are not conclusive.
- **The test sets were used more than once.** Pavia was scored for four versions of our model, LongKou three, Houston two. Settings were chosen on development data (below), but the decision to keep developing was made after seeing test scores. This makes our numbers somewhat optimistic. All versions are in `results/`.
- **Unequal information on Pavia and LongKou.** SpikeCQA self-trains on the unlabelled spectra of the whole scene, test pixels included (transductive). It never receives test labels or test positions. MS2GCAN uses the full scene only for normalisation. Without this step, the average of the three label-only networks in the final run scored 96.72 on Pavia and 96.43 on LongKou (`stages` in the result files), so about half of the Pavia gain remains without it. The final Houston model has no self-training.
- **Pavia split.** MS2GCAN's disjoint Pavia split files could not be found, so this uses its `PU_normal` protocol (0.2% per class, random). Do not compare with papers that use the disjoint split. In random splits, patches around training and test pixels overlap.
- **Unequal tuning.** MS2GCAN ran with its authors' settings (200 epochs). A longer run at a higher learning rate gave lower OA: 95.10 on Pavia, 95.90 on LongKou. It was not tuned further.

The full write-up is in [`report/SpikeCQA_report.pdf`](report/SpikeCQA_report.pdf).

## Method

1. Learnable-leak spiking neurons (surrogate gradient, 3 time steps) encode each pixel's spectrum, followed by a spiking 3x3 + 5x5 depthwise block.
2. The centre pixel gathers information from its window over two hops, weighted by spike-code similarity, spectral similarity and distance. These weights use a softmax, and input and readout are real-valued, so the network is not purely spike-driven.
3. Pavia and LongKou: networks with 11, 19 and 27 pixel windows are trained on the labels. Their averaged, smoothed predictions give pseudo-labels for one final 19 pixel network, whose output is smoothed once over similar neighbouring pixels.
4. Houston: one 27 pixel network trained on the labels only.

Settings were chosen on two Salinas splits, Indian Pines, and held-out regions of the Houston *training* set.

## Run

Needs PyTorch, SciPy and scikit-learn; the MS2GCAN baseline also needs SpikingJelly and its own source folder.

```bash
python prepare.py RAW_DIR DATA_DIR PU
```

```bash
python run.py --data DATA_DIR/PU.npz --name PU --model cqa --out results/PU_spikecqa.json
```

```bash
python run.py --data DATA_DIR/PU.npz --name PU --model ms2gcan --baseline-dir MS2GCAN-main --out results/PU_ms2gcan.json
```

Scene names are `PU`, `WHLK` and `HU`. `prepare.py` expects `PaviaU.mat` and `PaviaU_gt.mat`; `LK.bsq` and `LK_WHU-Hi-LongKou_gt.bsq`; or `dfc2013.mat`. Do not use more threads than CPU cores.

## Data credits

Data files are not included. Houston 2013: IEEE GRSS Data Fusion Contest 2013, University of Houston and NCALM; it may not be redistributed. WHU-Hi-LongKou: Wuhan University, academic use only. Pavia University: University of Pavia.
