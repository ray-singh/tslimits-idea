# Sub-Millisecond Uncertainty: Research & Execution Plan

**Target:** TS-LIMITS Workshop @ NeurIPS 2026, Paris
**Format:** Short paper (verify exact page limit — see Open Items)
**Window:** ~2 weeks from Aug 13, 2026

---

## 1. Research question

> How does the compute budget spent obtaining a probabilistic forecast — via MC-Dropout sample count and/or model capacity — trade off against calibration quality, in a high-frequency limit order book (LOB) price-movement forecasting setting where inference latency is operationally binding?

**Core deliverable:** an empirical latency–calibration Pareto frontier for Bayesian LOB forecasting, plus an identified "elbow" — the point below which cutting latency further causes calibration to degrade sharply while accuracy barely moves.

## 2. Positioning (from lit review)

Three threads that don't currently talk to each other:

1. **BDLOB** (Zhang, Zohren, Roberts, 2018) — MC-Dropout on LOB data improves trading utility, but never measures the latency cost of obtaining that uncertainty, and evaluates via trading P&L rather than formal calibration metrics.
2. **MC-sample-vs-latency-vs-calibration sweeps exist, but only for LLMs** (Bayesian-LoRA, adapter-rank papers on QA benchmarks) — validates the experimental pattern, but never applied where latency is measured in milliseconds rather than seconds, and never on time series.
3. **HFT latency-engineering literature** (NVIDIA benchmarks, FPGA accelerators) optimizes point-prediction speed only, never uncertainty quality.

**Your claim:** first empirical characterization of this trade-off specifically in the domain where latency constraints are most extreme and consequential.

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
- **Elbow detection:** fit a simple saturating curve (e.g. ECE ≈ a + b/S) and identify where marginal calibration gain per unit latency drops below some threshold — this is your "sub-millisecond" headline claim: "below X ms (S < k samples), calibration error rises sharply by Y% while accuracy is statistically indistinguishable from the full-budget setting."
- **Significance:** bootstrap CIs on accuracy/F1 across S to confirm accuracy really does plateau while calibration keeps moving (that dissociation is the paper's core finding)
- **Reliability diagrams** at 2-3 representative S values (very low, elbow point, high) — strong, cheap figure for a short paper

## 8. Timeline (14 days from Aug 13)

| Days | Task | Platform |
|---|---|---|
| 1-2 | Download FI-2010, adapt an existing repo's data pipeline, verify format | Kaggle/Colab |
| 3-4 | Implement backbone, train deterministic baseline, confirm F1 near published numbers | Kaggle/Colab |
| 5 | Add MC-Dropout inference path, temperature scaling, calibration metrics (ECE/Brier/NLL/reliability diagrams) | Kaggle/Colab |
| 6-7 | Main MC-sample sweep — **latency profiling specifically on RunPod** | RunPod (dedicated) |
| 8 | Secondary capacity sweep + ensemble baseline if time allows | Kaggle/Colab + RunPod buffer |
| 9-10 | Analysis: elbow fit, bootstrap CIs, Pareto/reliability figures | Local/Kaggle |
| 11-13 | Writing | — |
| 14 | Buffer, anonymization check, submit | — |

This leaves your RunPod budget mostly untouched until days 6-8, when you actually need dedicated hardware for clean timing — everything upstream is free-tier.

## 9. Suggested paper structure (short-paper length)

1. **Intro** — HFT needs both speed and reliable uncertainty; nobody has measured what one costs the other
2. **Related work** — the three threads from §2, explicitly
3. **Method** — backbone, MC-Dropout, temperature-scaling baseline, metrics
4. **Experiments** — Pareto frontier, elbow, reliability diagrams, capacity sweep if included
5. **Discussion** — practical recommendation (e.g. "S=k is the sweet spot for latency budgets under X ms"), limitations (FI-2010's known small-scale/staleness — DeepLOB's own paper flags this), future work (LSE-scale validation, hardware-specific deployment)

## 10. Risks & mitigations

- **Cloud latency noise** → dedicated GPU + percentile reporting (§6)
- **FI-2010 too small/stale to be convincing alone** → acknowledge explicitly as a limitation (the DeepLOB authors say this themselves), frame as a controlled academic benchmark rather than a production claim
- **Temperature scaling matches MC-Dropout too well** → this isn't a failure, it's a finding — report it honestly, it strengthens the paper's rigor
- **Running out of time before the capacity sweep** → it's explicitly marked optional; the MC-sample sweep + baselines is a complete paper on its own

## 11. Open items — verify before finalizing

- **TS-LIMITS exact deadline and page limit**: the workshop site (ts-limits.github.io) is JavaScript-rendered and didn't return dates/page-limit text to my fetch. Open it directly in a browser and confirm before you lock in your timeline — general NeurIPS workshops have been suggesting Aug 29, 2026, but this isn't confirmed specifically for TS-LIMITS.
- Confirm OpenReview submission portal is live for TS-LIMITS specifically.
