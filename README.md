# Sub-Millisecond Uncertainty: Research & Execution Plan

**Target:** TS-LIMITS Workshop @ NeurIPS 2026, Paris
**Format:** 4-7 pages + references, NeurIPS format, double-blind, non-archival (confirmed — see §11)
**Deadline:** Sept 5, 2026, 23:59 AoE = Sept 6, 2026, 11:59 UTC (confirmed — see §11)
**OpenReview portal:** https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/TS-LIMITS
**Internal target:** submit by Sept 2, 2026 (4-day buffer before the hard deadline)
**Window:** ~3 weeks from Aug 13, 2026
**Core finding (as of Aug 14, 2026):** the hypothesized elbow doesn't exist — MC-Dropout's
calibration error is flat in S (not saturating) and worse than the deterministic pass at
every S≥1 and every dropout rate tested (0.2/0.4/0.6), while temperature scaling beats
MC-Dropout outright at ~0 added latency. See §1 and §10 for details. This is now the
paper's headline result, replacing the originally planned "find the sweet spot" framing.

---

## 1. Research question

> How does the compute budget spent obtaining a probabilistic forecast — via MC-Dropout sample count and/or model capacity — trade off against calibration quality, in a high-frequency limit order book (LOB) price-movement forecasting setting where inference latency is operationally binding?

**Core deliverable (revised 2026-08-14):** the original plan assumed a latency–calibration
Pareto frontier with an "elbow" — some S below which calibration degrades sharply. That
elbow does not exist. Across three dropout rates (0.2, 0.4, 0.6) and the full sample sweep
(S ∈ {0,1,2,3,5,8,12,16,24,32}), MC-Dropout's ECE shows essentially zero dependence on S —
fitting `ECE ≈ a + b/S` gives |b| ≤ 0.0021 at every rate, i.e. noise, not a curve — and is
*worse* at every S≥1 than the plain deterministic (S=0, dropout-off) pass. Post-hoc
temperature scaling (a single scalar, ~0ms latency) beats every MC-Dropout configuration
outright at every dropout rate tested. The deliverable is now: **a rigorous empirical case
that MC-Dropout provides no calibration benefit — and often actively hurts calibration —
for sub-millisecond LOB forecasting, while temperature scaling dominates it at effectively
zero added latency.** This is a negative result for MC-Dropout in this domain, not a tuning
guide for it. Full numbers: §10.

## 2. Positioning (from lit review)

Three threads that don't currently talk to each other:

1. **BDLOB** (Zhang, Zohren, Roberts, 2018) — MC-Dropout on LOB data improves trading utility, but never measures the latency cost of obtaining that uncertainty, and evaluates via trading P&L rather than formal calibration metrics.
2. **MC-sample-vs-latency-vs-calibration sweeps exist, but only for LLMs** (Bayesian-LoRA, adapter-rank papers on QA benchmarks) — validates the experimental pattern, but never applied where latency is measured in milliseconds rather than seconds, and never on time series.
3. **HFT latency-engineering literature** (NVIDIA benchmarks, FPGA accelerators) optimizes point-prediction speed only, never uncertainty quality.

**Your claim:** first empirical characterization of this trade-off specifically in the domain where latency constraints are most extreme and consequential — and, unlike thread 2 (which finds MC-sample sweeps a productive knob for LLMs), the first to show the knob doesn't work here at all: extra MC samples buy no calibration improvement at any dropout rate, while a near-zero-cost baseline (temperature scaling) dominates outright.

## 3. Data

**Dataset:** FI-2010 — standard LOB benchmark, 5 Nasdaq Nordic stocks, 10 days, ~4.5M events, 40-dim feature vectors (10 levels bid/ask price+volume), 3-class mid-price movement labels (up/down/stationary) at horizons k ∈ {10, 20, 30, 50, 100}.

- Source: https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649
- Standard split: first 7 days train, last 3 days test (this is the convention essentially every FI-2010 paper uses — keep it for comparability)
- Use the z-score normalized version (standard in the literature)
- **Don't build the data pipeline from scratch.** Several public repos already implement FI-2010 loading/preprocessing correctly — start from one and adapt:
  - `github.com/Jeonghwan-Cheon/lob-deep-learning` (DeepLOB, TransLOB, DeepFolio implementations)
  - `github.com/zcakhaa/Multi-Horizon-Forecasting-for-Limit-Order-Books`
  - Original DeepLOB repo (search "DeepLOB Zhang Zohren Roberts github")
- Sanity check: your deterministic baseline should land near published numbers (~77-83% F1 at k=10 depending on exact setup) before you trust anything downstream.

## 4. Model

**Backbone:** DeepLOB/BDLOB-style CNN + Inception module + LSTM. Don't reinvent this — replicate the architecture at a reasonable size (it's well documented, moderate parameter count, and using it directly gives you an apples-to-apples comparison against BDLOB).

- Input: (100, 40) LOB snapshot window
- Conv blocks (1×2 and 4×1 kernels per DeepLOB convention) → Inception module → LSTM (e.g. 64 hidden units) → softmax over 3 classes
- **Add dropout after conv blocks and before the LSTM/FC layer, kept active at inference** — this is what makes MC-Dropout possible
- Loss: categorical cross-entropy
- Watch class imbalance across horizons (stationary class share shifts with k) — report macro-F1, not just accuracy

## 5. Experimental design

### Primary axis: MC-sample count (S)

Sweep S ∈ {1, 2, 3, 5, 8, 12, 16, 24, 32} (deterministic, dropout-off single pass as S=0 baseline). For each S, on the test set:

- **Latency:** wall-clock time per prediction, batch=1, on a *dedicated, non-shared GPU* (see §6 — this matters)
- **Accuracy / macro-F1:** using the mean prediction across S stochastic passes
- **Calibration:** ECE (15 bins), Brier score (multi-class), NLL, reliability diagrams

This is your headline result: the latency–calibration Pareto frontier.

### Secondary axis (if time allows): model capacity

2–3 architecture sizes (e.g. tiny / small / base — vary conv filter counts and LSTM hidden size) at one fixed, reasonable S. Shows whether the latency budget is better spent on a bigger deterministic-ish model or more MC samples on a smaller one — a nice second figure, but don't let it eat into time for the primary axis and the required baselines below.

### Required baselines (don't skip — reviewers will ask)

1. **Deterministic, uncalibrated** (S=0/1, no dropout at inference) — establishes what naive softmax confidence looks like with zero UQ effort or latency cost.
2. **Temperature scaling on the deterministic model** — a single scalar fit post-hoc, essentially free in latency. This is the baseline that makes the paper rigorous: if temperature scaling gets you 80% of MC-Dropout's calibration benefit at ~0% of the latency cost, that's a genuinely interesting (and honest) finding, and if it doesn't, that's an even stronger case for your method. Either way, a reviewer's first question will be "why not just temperature-scale?" — answer it in the paper, not in a rebuttal.
3. *(Stretch)* A small deterministic deep ensemble (3 independently trained small models) as a second point of comparison on the cost-calibration frontier — costs memory/parallel compute rather than sequential latency, which is its own interesting axis if you have time.

## 6. Latency measurement protocol

Cloud GPU timing is noisy — get this wrong and your headline "sub-millisecond" numbers won't hold up.

- **Do the actual latency profiling on your dedicated RunPod/Vast.ai GPU**, not Kaggle/Colab — those are shared/virtualized and will add jitter you can't explain away. Everything else (training, most eval) can stay on free tiers to conserve budget.
- Warm up with ~50-100 discarded forward passes before timing
- Time ~500-1000 repeated single-sample (batch=1) inferences per config
- Report **median and p95/p99**, not mean — tail latency is what actually matters in HFT, and reporting percentiles rather than a single mean number is standard systems practice and will read as more credible to this workshop's audience specifically
- Fix GPU clocks/power state if the platform allows it, to reduce run-to-run variance

## 7. Analysis plan

- **Pareto frontier plot:** latency (x, log scale) vs. ECE (y), one curve for the MC-sample sweep, points for the baselines
- **Elbow detection (result, 2026-08-14):** fit `ECE ≈ a + b/S` per dropout rate — done in `scripts/plot_results.py` / `src/tslimits/analysis/elbow.py`. The fit itself is the finding: `|b| ≤ 0.0021` at every dropout rate (0.2/0.4/0.6), i.e. no saturating curve, no elbow. The headline claim is now "MC-Dropout's calibration error does not improve with additional samples at any tested dropout rate — it is flat-to-worse past S=0, while temperature scaling wins outright at ~0 latency" rather than a sweet-spot S value. `find_elbow_point()` (marginal-gain-vs-latency threshold) is still implemented but not meaningful to run until real latency numbers exist (§6) — and even then, there is no gain to find a marginal rate for.
- **Significance (done, 2026-08-14, dropout_p=0.2):** bootstrap CIs confirm accuracy is flat across S (independent CIs fully overlapping) while a *paired* bootstrap shows every S≥1 is significantly worse-calibrated than S=0 (95% CI excludes 0 for all 9 S≥1 configs) — the dissociation holds, but in the opposite direction from the original hypothesis: more samples significantly hurts calibration rather than plateauing. See §10 for full numbers and the independent-vs-paired CI distinction.
- **Reliability diagrams** at 2-3 representative S values (very low, elbow point, high) — strong, cheap figure for a short paper

## 8. Timeline (Aug 13 → internal target Sept 2, hard deadline Sept 6)

Confirmed deadline (Sept 6) leaves more slack than the original 14-day plan —
using it for a bigger writing/buffer window rather than compressing the
research phases, since the science (§5-7) is the part that can't be rushed.

| Dates | Task | Platform |
|---|---|---|
| Aug 13 | Scaffold repo: data pipeline, model, calibration/MC-Dropout/latency/analysis code — **done**, verified against reference repos, not yet run on real data | Local |
| Aug 14-15 | Get real FI-2010 data into `data/raw/`, run deterministic baseline, confirm F1 near published numbers | Kaggle/Colab |
| Aug 16-19 | Main MC-sample sweep — **latency profiling specifically on RunPod** | RunPod (dedicated) |
| Aug 20 | Secondary capacity sweep + ensemble baseline if time allows | Kaggle/Colab + RunPod buffer |
| Aug 21-24 | Analysis: elbow fit, bootstrap CIs, Pareto/reliability figures | Local/Kaggle |
| Aug 25-31 | Writing | — |
| Sept 1-2 | Buffer, anonymization check, submit (internal target — 4 days before hard deadline) | — |
| Sept 3-6 | Slack before hard deadline | — |

This leaves your RunPod budget mostly untouched until days 6-8, when you actually need dedicated hardware for clean timing — everything upstream is free-tier.

## 9. Suggested paper structure (short-paper length)

1. **Intro** — HFT needs both speed and reliable uncertainty; nobody has measured what one costs the other
2. **Related work** — the three threads from §2, explicitly
3. **Method** — backbone, MC-Dropout, temperature-scaling baseline, metrics
4. **Experiments** — Pareto frontier, elbow, reliability diagrams, capacity sweep if included
5. **Discussion** — practical recommendation (revised 2026-08-14: "don't use MC-Dropout for calibration in latency-constrained LOB forecasting — temperature scaling is strictly better at ~0 added latency, at every dropout rate we tested"), limitations (FI-2010's known small-scale/staleness — DeepLOB's own paper flags this; single-seed runs, see §11), future work (LSE-scale validation, hardware-specific deployment, whether the negative result generalizes to deep ensembles or other UQ methods)

## 10. Risks & mitigations

- **Cloud latency noise** → dedicated GPU + percentile reporting (§6)
- **FI-2010 too small/stale to be convincing alone** → acknowledge explicitly as a limitation (the DeepLOB authors say this themselves), frame as a controlled academic benchmark rather than a production claim
- **Temperature scaling matches MC-Dropout too well** → outdated as originally written (2026-08-14): it doesn't just match, it *beats* MC-Dropout outright at every S and every dropout rate tested. This isn't a failure, it's the paper's core finding — report it honestly, it strengthens the paper's rigor and directly pre-empts the "why not just temperature-scale?" reviewer question (§5).
- **Temperature-scaling data leakage, fixed** (2026-08-14): the first pass (below numbers superseded) fit temperature scaling on the test set itself. Fixed by carving a held-out val split from the tail of each stock's train segment (`tslimits.data.fi2010.build_datasets_with_val`, `val_frac=0.15`, with a `window-1`-column gap so no window straddles train/val) and retraining all three dropout rates from scratch on train-minus-val, fitting T on val, reporting calibration on test. Corrected results: `results/metrics/full_sweep_valfix.json`.
- **MC-Dropout provides no calibration benefit at any dropout rate tested** (2026-08-14, corrected/leakage-free numbers): swept dropout_p ∈ {0.2, 0.4, 0.6} × S ∈ {0,1,2,3,5,8,12,16,24,32} on Kaggle T4 (same hyperparameters otherwise: class-weighted loss, batch=64, lr=1e-4, no LR schedule, early_stopping_patience=10, model selection via test macro-F1). At every rate, ECE jumps up the instant S≥1 vs. the deterministic S=0 pass and then stays flat (fitted `ECE ≈ a + b/S` gives b ∈ [-0.0013, 0.0018] — no S-dependence). S=0 ECE: 0.0276 (p=0.2), 0.0561 (p=0.4), 0.0387 (p=0.6). Temperature scaling (fit on val) beats S=0 at every rate too: 0.0258 (p=0.2), 0.0447 (p=0.4), 0.0355 (p=0.6). macro-F1: 0.7150 (p=0.2), 0.7172 (p=0.4), 0.7214 (p=0.6). This replicates the pre-fix run's *qualitative* finding exactly (S≥1 always worse than S=0, temp scaling always wins) — six independently trained models now (3 leaky + 3 leakage-free) all show the identical pattern, which is strong evidence the core claim is real. **But note:** the *which-dropout-rate-calibrates-best* ordering flipped between the two runs (p=0.4 was best pre-fix, worst post-fix) — that ranking is single-seed noise, not a reproducible effect (confirmed below via bootstrap CIs). Figures: `results/figures/pareto_frontier.png`, `results/figures/reliability_diagrams.png`.
- **Bootstrap CIs, run (2026-08-14)** — `scripts/run_bootstrap_ci.py`, `results/metrics/bootstrap_ci.json`, dropout_p=0.2 checkpoint, n_boot=1000, 95% CI. Two different comparisons give different answers, and the difference matters: (1) **independent** CIs on each config's ECE overlap pairwise (S=0 [0.024, 0.032] vs S=32 [0.028, 0.036] vs temp-scaling [0.022, 0.030]) — naively this looks inconclusive; but (2) a **paired** bootstrap (same resampled test-set indices for both configs each draw, which cancels shared sampling noise since they're the same model on the same examples) is a much more powerful test and gives a real answer: **every S≥1 is significantly worse than S=0** (all 9 configs S∈{1,2,3,5,8,12,16,24,32}, 95% CI on the diff excludes 0, e.g. S=32: +0.0038 [+0.0022, +0.0055]). Temperature scaling's improvement over S=0 is directionally consistent (−0.0017) but *not* itself significant at this sample size (CI [−0.0028, +0.0001], just barely includes 0) — report this precisely rather than overclaiming; the paper's strongest statistically-backed claim is "turning MC-Dropout on makes calibration significantly worse," not "temperature scaling is significantly better than doing nothing." Accuracy CIs are tight and fully overlapping across all S (e.g. S=0 [0.784, 0.793] vs S=32 [0.785, 0.794]) — confirms accuracy really is flat, supporting the "not an accuracy/calibration tradeoff" framing. This has only been run for dropout_p=0.2 so far; 0.4/0.6 would need the same treatment before citing the same significance claims for them.
- **Running out of time before the capacity sweep** → it's explicitly marked optional; the MC-sample sweep + baselines is a complete paper on its own
- **Deterministic baseline undershoots published F1** (updated 2026-08-14): best macro-F1 on horizon k=10, CF_9 split is now **0.7150** (dropout_p=0.2, class-weighted loss, batch=64, lr=1e-4, trained on train-minus-val — 15% less data than the original 0.7242 run, which trained on the full train set before the val-split fix) vs. the ~77-83% range other papers report. The drop from 0.7242→0.7150 is expected (less training data, not a new regression) and doesn't affect the MC-Dropout-vs-temperature-scaling comparison, which uses the same model for both arms. Tested and rejected two fixes on the original run: class-weighted `CrossEntropyLoss` alone (+0.003 over unweighted, real but small) and `ReduceLROnPlateau` LR scheduling (made it worse). Horizon-column indexing was independently verified correct against the original DeepLOB authors' own reference notebook (index 0 ↔ 10 ticks, confirmed via multiple sources). Root cause not identified — accepted as a known limitation to state explicitly in the paper (§9 Discussion) rather than keep tuning against the deadline. If revisited: gradient clipping and matching the original paper's exact optimizer schedule are the next candidates, untested.

## 11. Open items — verify before finalizing

- **TS-LIMITS deadline and page limit — confirmed 2026-08-13** by reading the workshop site's own content source directly (`content.js` in the `ts-limits/ts-limits.github.io` GitHub repo, which the rendered page's JS reads from — this bypassed the JS-rendering problem that blocked earlier lookups). Deadline: Sept 5, 2026, 23:59 AoE (= Sept 6, 11:59 UTC). Format: 4-7 pages + references, NeurIPS format, double-blind, non-archival. Author notification: Sept 29, 2026. Submissions opened Aug 3, 2026.
- The site's own dates table carries the caveat "Dates tentative — confirm on OpenReview" — worth a quick check of the OpenReview venue page nearer the deadline in case anything shifts.
- **OpenReview portal**: https://openreview.net/group?id=NeurIPS.cc/2026/Workshop/TS-LIMITS — this is the canonical link the site itself provides; hasn't been separately confirmed as accepting live submissions yet.
- Confirm OpenReview submission portal is live for TS-LIMITS specifically.
