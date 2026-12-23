# E000001 — Tropical (max-plus) layer vs dense layer on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000001 |
| Techniques | tropical (max-plus) layer, compute-matched comparison, TOST equivalence testing |
| References | [1], [2], [3], [4], [5], [6] |
| Pros / cons | + Dense head: 89.65% test accuracy, stable across hyperparameters; Hybrid head costs half the accuracy loss of all-tropical / − Max-plus head: -3.89 pp (95% CI -4.28 to -3.51) at equal ops; 28% slower training in naive PyTorch; Much more hyperparameter-sensitive; needs BN (+1.6 pp) |
| Potential benefits | None shown for accuracy; multiplier-free hardware or sparsity remain untested |
| Processing time | 01:20:38 |
| Conclusion | Max-plus head is 3.9 pp worse than dense at equal ops and tuning (CIFAR-10, 10 seeds) |
| Concluded on | 2026-12-19 |
| Fields that may benefit | efficient inference, multiplier-free hardware |
| Relevance at conclusion | 2.13 |
| Relevance at last commit | 2.20 |
| DOI (Zenodo) | [10.5281/zenodo.25544119](https://doi.org/10.5281/zenodo.25544119) (all versions); v1.0.0: [10.5281/zenodo.25544120](https://doi.org/10.5281/zenodo.25544120) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000001](https://huggingface.co/datasets/Vigomba/experimentsAI-E000001) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).



Status: **concluded** (ERS approved by the author) · Concluded on: 2026-12-19 · ERS at conclusion: 2.13 · ERS at last commit: 2.20 · Total processing time: 1.3 h (all runs in `logs/runs.jsonl`, including smoke tests)

## 1. Intention and hypothesis

Tropical (max-plus) layers replace multiply-accumulate with add-and-max, so they need no
multiplications and are piecewise-linear by construction. They are rarely used in practice,
and reports on their trainability and accuracy are scattered. This experiment asks whether,
in an otherwise identical small CNN, replacing the dense hidden layers of the classifier head
by max-plus layers changes CIFAR-10 test accuracy at equal operation count and equal tuning budget.

- **H1:** the mean test accuracy of the tropical-head network differs from that of the dense-head
  network by at least **1.0 percentage point** (minimum effect of interest, two-sided).
- **H0 (equivalence version):** |Δ| ≥ 1.0 pp is rejected only if TOST at α = 0.05 shows
  the true difference lies inside ±1.0 pp; otherwise the result is "inconclusive".
- **Pre-registered on 2026-12-19**, before any tuning or final run, by the git commit whose message
  starts with `E000001 pre-registration` on branch `exp/E000001-tropical-vs-dense`.
  (Only a 1-epoch speed smoke test, `--stage smoke`, may precede the first tuning run; it is logged
  in `logs/runs.jsonl` and counted in processing time, and its accuracy is not used.)

## 2. Methodology

### 2.1 Data
CIFAR-10 (Krizhevsky 2009), 50 000 train / 10 000 test, downloaded by torchvision, MIT-like research
use. Per-channel normalization. Training augmentation: reflect-pad-4 random crop + horizontal flip.
Tuning uses a fixed 45 000 / 5 000 train/validation split (permutation seed 12345); the test set is
touched only by the final runs. Checksums are those verified by torchvision.

### 2.2 Models
Shared convolutional trunk, identical for all arms: conv3×3(64)-BN-ReLU, conv3×3(64)-BN-ReLU-pool,
conv3×3(128)-BN-ReLU-pool, conv3×3(128)-BN-ReLU-pool, global average pool → 128 features.
Then a 2-layer head of width 256 and a linear classifier (256 → 10).

| Arm | Head layers |
|---|---|
| `dense` (baseline) | Linear → BN → ReLU, twice |
| `tropical` (treatment) | max-plus → BN, twice (no ReLU: max-plus is already non-linear) |
| `tropical_nonorm` (ablation A1) | max-plus, twice, no BN |
| `hybrid` (ablation A2) | max-plus → BN, then Linear → BN → ReLU |

Max-plus layer: `y_j = max_i (x_i + W_ji) + b_j`. **Compute matching:** both layer types have the same
shapes and the same counted operations per example, 2·d_in·d_out (dense: multiplies + adds;
max-plus: adds + comparisons), so the two swappable layers cost 2·128·256 + 2·256·256 = 196 608 ops
per example in every arm, trunk and classifier unchanged. Same epochs, same batch size. Because a naive
max-plus kernel is slower in wall-clock than a cuBLAS matmul, **mean training seconds per run are reported
for every arm** as a secondary result; no wall-clock-matched comparison is part of the confirmatory analysis.
Parameter counts are identical (weights + biases of the same shapes).

### 2.3 Parameters
AdamW, OneCycle schedule (15% warm-up, cosine decay), batch 256, bf16 autocast, channels-last.
Tuned (same search space for all arms): peak learning rate log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1],
head-weight init multiplier log-U[0.1, 3] (weight std = multiplier / √fan_in).
**Equal tuning budget:** 12 random-search trials per arm; trial *i* uses the same sampled values in every
arm (sampler seed 20261219); 15 epochs on the 45k/5k split with one seed (1000); selection by validation
accuracy. Epochs for final runs: 30. Full table in `configs/search_space.yaml`.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch of the final run (no early stopping,
no checkpoint selection). **Secondary:** training seconds per run, divergence count, tuning-trial spread.

### 2.5 Procedure
1. Tune each of the four arms (48 trials). 2. Run the best configuration of each arm with **10 seeds**
(0–9) on the full training set, evaluating on the test set once at the end. 3. Analyze with
`scripts/analyze.py`. A run that diverges (non-finite loss) is scored at chance (10%) and counted;
no run is discarded. All runs, including failures, are in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds and 95% t-interval. Comparison of each treatment arm with `dense`:
Welch two-sample t-test on accuracy (two-sided), difference with 95% CI, Cohen's d with pooled SD.
**Confirmatory family = 3 comparisons** (`tropical`, `tropical_nonorm`, `hybrid` vs `dense`); p-values
are **Holm-corrected** over this family at α = 0.05. **TOST** with margin ±1.0 pp is reported for each
comparison (equivalence if both one-sided p < 0.05). Interpretation rules fixed in advance:
Holm-significant and |Δ| ≥ 1 pp → difference; TOST significant → equivalent; neither → inconclusive.
No other tests are confirmatory; anything else is labelled exploratory.

### 2.7 Reproduce
```bash
cd experiments/E000001-tropical-vs-dense
uv sync --frozen && bash scripts/reproduce.sh
```
Expected outputs: `results/summary.md`, `results/summary.json`, `results/accuracy.png`. Observed runtime: about 1.3 h on the machine below (48 tuning trials of 15 epochs, 40 final runs of 30 epochs). The one-command path has been run stage by stage, not yet from a fresh clone.

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS;
NVIDIA driver 621.01 (CUDA 13.5 supported by the driver; PyTorch ships its own CUDA runtime); RTX 3060 12 GB;
uv 0.14.0; Python 3.12; package versions and hashes in `uv.lock`. Not bit-deterministic (cuDNN
non-deterministic kernels), seeds fix initialization, data order and augmentation.

## 3. Results

All numbers come from `scripts/analyze.py` (`results/summary.md`). The analysis followed the pre-registered plan; nothing was changed after seeing results. Test accuracy, last epoch, 10 seeds per arm, best configuration per arm from 12 tuning trials.

### 3.1 Main result

| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|
| dense | 10 | 89.65 ± 0.23 | [89.49, 89.81] | 67 | 0 | 88.20 / 84.73 |
| hybrid | 10 | 87.71 ± 0.27 | [87.51, 87.90] | 73 | 0 | 84.36 / 76.24 |
| tropical | 10 | 85.75 ± 0.52 | [85.38, 86.12] | 86 | 0 | 80.96 / 73.27 |
| tropical_nonorm | 10 | 84.15 ± 0.45 | [83.83, 84.47] | 86 | 0 | 80.50 / 69.12 |

Difference vs `dense` (accuracy points; Welch two-sided; Holm over 3 comparisons; TOST margin ±1.0 pp):

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| tropical | −3.89 | [−4.28, −3.51] | −9.76 | 3.1e−11 | 3.1e−11 | 1.0000 | no |
| tropical_nonorm | −5.50 | [−5.84, −5.15] | −15.43 | 2.1e−14 | 6.3e−14 | 1.0000 | no |
| hybrid | −1.94 | [−2.18, −1.71] | −7.83 | 1.5e−12 | 3.0e−12 | 1.0000 | no |

**Verdict under the pre-registered rules:** H1 is supported. The tropical head is worse than the dense head by 3.89 pp (95% CI −4.28 to −3.51), far beyond the 1.0 pp minimum effect; equivalence is rejected. Figure: `results/accuracy.png`. Secondary: a max-plus run takes 86 s vs 67 s for dense (+28%, naive PyTorch broadcast implementation, bf16).

### 3.2 Ablations
- **A1 (no BN after max-plus):** −1.60 pp relative to `tropical` (84.15 vs 85.75; exploratory, not in the confirmatory family). Normalization is important for max-plus layers.
- **A2 (max-plus then dense):** 87.71 %, 1.94 pp below dense but 1.96 pp above all-tropical (exploratory). Replacing only the first head layer costs half as much as replacing both.
- Hyperparameter sensitivity: median validation accuracy over the 12 identical trials was 84.7 % (dense) vs 73.3 % (tropical) and 69.1 % (no-BN), so max-plus heads are much more sensitive to learning rate, weight decay and initialization scale.

### 3.3 Negative and unexpected findings
- The treatment is the negative result here: max-plus heads did not match dense heads at equal operation count and equal tuning budget.
- `hybrid` and `tropical` selected the same sampled hyperparameters (trial draws are shared across arms and trial 2's draw won for both); this is a coincidence of the shared sampler, not a bug.
- No run diverged in any arm.

### 3.4 Threats to validity
1. **One dataset, one architecture, one head width (256), 30 epochs.** Nothing here speaks to deeper or fully tropical networks, other tasks, or longer training; some literature reports faster early convergence for max-plus layers.
2. **Tuning budget:** 12 random trials per arm, 15 epochs, 1 seed. The budget is equal, but max-plus layers may need a different search space (the tropical best init multiplier, 2.06, is inside but not at the edge of [0.1, 3]); a larger search could narrow the gap. The final epochs (30) are longer than the tuning epochs (15).
3. **Equal-FLOPs, not equal-wall-clock:** tropical is 28 % slower per run here because of the naive implementation; a custom kernel could change that, but not accuracy.
4. **Interpretation of "compute-matched":** operation counts are matched by construction (2·d_in·d_out); real hardware cost differs.
5. **Not bit-deterministic** (cuDNN), and the stated environment is a single machine.
6. Welch tests assume approximately normal accuracies; with n = 10 and effects this large, conclusions do not depend on that assumption.

### 3.5 Findings registered
- **F-001 (negative for tropical):** max-plus head vs dense head, CIFAR-10, equal ops and tuning: Δ = −3.89 pp (95% CI [−4.28, −3.51], n = 10 seeds per arm, d = −9.76, Holm p = 3e−11, TOST not equivalent within ±1 pp).
- **F-002 (exploratory):** batch normalization after max-plus layers adds +1.60 pp (84.15 → 85.75, n = 10 per arm).
- **F-003 (confirmatory):** hybrid (first head layer max-plus, second dense) vs dense: Δ = −1.94 pp (95% CI [−2.18, −1.71], d = −7.83, Holm p = 3e−12).

## 4. Paper draft

**Abstract.** Max-plus (tropical) layers replace multiply-accumulate by add-and-max and are a candidate for multiplier-free inference. We test whether replacing the two hidden layers of a small CNN's classifier head by max-plus layers changes CIFAR-10 accuracy at equal operation count and equal tuning budget (12 random-search trials per arm). With 10 seeds per arm and pre-registered Welch tests with Holm correction and TOST, the max-plus head is 3.89 pp worse than the dense head (95% CI −4.28 to −3.51, d = −9.8), removing batch normalization costs a further 1.6 pp, and a hybrid head recovers about half of the gap (−1.94 pp). Max-plus heads were also far more sensitive to hyperparameters. In this setting, we find no accuracy benefit that would offset the lack of speed-up.

**Introduction.** Tropical geometry gives an exact description of piecewise-linear networks [5] and max-plus ("morphological") layers have been proposed as multiplier-free building blocks [1–4]. Reported gains are mostly about sparsity, convergence speed or multiplication count, while a controlled accuracy comparison under equal tuning effort is rarely stated explicitly. We provide one for a small, fully reproducible setting.

**Related work.** Hybrid linear-morphological networks that replace the classifier head by max-plus blocks and are tested on CIFAR-10 [1]; training of deep morphological networks [2]; tropical convolutions [3] and compound/parallel tropical convolutions [4]; expressivity results from tropical geometry [5].

**Methods.** See section 2.

**Results.** See section 3.

**Discussion.** The result does not contradict claims of faster early convergence or sparsity, which this experiment did not test. It does show that, with matched operations, matched tuning budget and 30 epochs, the dense head was both more accurate and less hyperparameter-sensitive. Normalization seems to matter more for max-plus layers, which is consistent with their sparse gradients (only the arg-max input receives gradient per output unit), though this mechanism was not tested.

**Conclusion.** A max-plus classifier head is a poor drop-in replacement for a dense head on CIFAR-10 at this scale. Next experiments (E000001b) could add a larger/longer search for max-plus heads, sparse initialization [1], or a fully tropical network.

## 5. Relevance score

Both dates: 2026-12-19. Scores are in `experiment.yaml` and computed by `tools/_common.py`; ERS = **2.13** (N 1.5, E 4, R 2.5, TRL 3 → T 1.25, A 0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | Max-plus classifier heads on CNNs with CIFAR-10 already exist in the literature [1], so this is a known method on a known dataset; the only novelty is the explicit equal-ops, equal-tuning-budget, multi-seed, pre-registered comparison with ablations. Literature search: 3 web queries, abstract-level only. |
| E evidence | 4 | 10 seeds, \|d\| = 9.8, p < 1e−10 (Holm), TOST rejects equivalence; one dataset and one architecture only, so not 5. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, logs and one-command script available, but the one-command path has not been run from a fresh clone and the runs are not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept for the idea in a small laboratory setting; no prototype or hardware work. |
| A applicability | 0 | No measurable practical gain: lower accuracy and 28 % slower runs. |
| C timeliness | 2.5 | Active but niche topic: several preprints on morphological/tropical networks appeared in 2025, far from central at major venues. |

Search queries: "tropical neural network max-plus layer image classification CIFAR-10 morphological network"; "Tropical Geometry of Deep Neural Networks Zhang Naitzat Lim ICML 2018"; "Smyrnis Maragos multiplierless sparse machine learning margin tropical polynomials".

## 6. References

Ordered from most to least relevant. Sources were seen as search results (titles and abstracts) and not read in full.

1. *Sparse Hybrid Linear-Morphological Networks*, arXiv:2504.09289 (https://arxiv.org/abs/2504.09289) — closest prior work: max-plus blocks replacing the classifier head of CNNs, evaluated on CIFAR-10.
2. *Training Deep Morphological Neural Networks as Universal Approximators*, arXiv:2505.09710 (https://arxiv.org/abs/2505.09710) — hybrid linear/morphological layers and training behaviour.
3. *An Alternative Practice of Tropical Convolution to Traditional Convolutional Neural Networks*, arXiv:2103.02096 (https://arxiv.org/abs/2103.02096) — tropical convolutions reducing multiplications, reported on MNIST and CIFAR-10.
4. *Compound and Parallel Modes of Tropical Convolutional Neural Networks*, arXiv:2504.06881 (https://arxiv.org/abs/2504.06881) — combined min-plus and max-plus kernels in ResNets.
5. L. Zhang, G. Naitzat, L.-H. Lim, *Tropical Geometry of Deep Neural Networks*, ICML 2018, PMLR 80:5824–5832 (https://proceedings.mlr.press/v80/zhang18i.html) — theory of tropical rational maps and piecewise-linear networks; background.
6. A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 — CIFAR-10 dataset.
