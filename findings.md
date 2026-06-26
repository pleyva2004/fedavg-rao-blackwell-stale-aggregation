# Findings

Extension: **Rao-Blackwellized FedAvg aggregation with a stale full-client
memory bank.** Parent: FedAvg, arXiv:1602.05629. Kind: experimental.

## What was tested

Two arms, identical in every respect except the **server aggregation rule**:

- **BASELINE** -- vanilla FedAvg, the paper's corrected weighted (Hajek)
  aggregation w_{t+1}=sum_{k in S}(n_k/m_t)w^k.
- **PROPOSED (RB)** -- full-client stale baseline + Horvitz-Thompson residual:
  g_RB = sum_k p_k b_k + sum_{k in S}(K/m)p_k(Delta_k - b_k).

Both share the same synthetic data, IID and non-IID partitions, RNG seed,
learning rate, local config (E=1, B=inf), client SGD, and the **same
sampled-client sequence** S_t. Softmax regression, K=100, C=0.1,
ill-conditioned blobs, target 95% test accuracy.

Three measurements:
- **M1** -- communication rounds to reach 95% accuracy (full training run).
- **M2** -- frozen-w server-update variance: at a fixed mid-training w, draw
  400 random client sets and compare tr Cov of the two server updates, swept
  over bank staleness (1, 5, 20 rounds).
- **M3** -- frozen-w bias ||E_S[g] - vbar|| vs the true full-client vbar
  (unbiasedness check).

## Measured stdout (verbatim)

```
========================================================================================
Rao-Blackwellized aggregation with stale full-client memory bank
Extension of FedAvg (McMahan et al. 2017, arXiv:1602.05629)
softmax regression | d=30 C_cls=10 K=100 clients frac=0.1 lr=1.0 n_bar=60 cond~30 | E=1 B=inf target=95%
BASELINE = vanilla FedAvg corrected HT aggregation.  PROPOSED = stale-bank Rao-Blackwell.
Identical data / partition / seed / lr / client-SGD / S_t sequence.
========================================================================================

M1  COMMUNICATION ROUNDS to reach 95% test accuracy  (lower is better)
partition       BASELINE   PROPOSED (RB)     delta
----------------------------------------------------------------------------------------
iid                   62              57+5 (1.09x)
noniid                55              58-3 (0.95x)

M2/M3  FROZEN-w SERVER-UPDATE VARIANCE & BIAS  (stale bank, 400 draws of S_t)
       trVar = trace of Cov of the server update across random S_t;
       bias = ||E_S[g] - vbar||;  stale_gap = rounds the bank lags W_frozen.
partition stale_gap   trVar_base     trVar_RB  var_ratio   bias_base    bias_RB   ||vbar||
----------------------------------------------------------------------------------------
iid               1    2.440e-03    2.189e-06    1114.49    3.17e-03   1.11e-04   1.12e-01
iid               5    2.440e-03    2.972e-05      82.11    3.17e-03   3.83e-04   1.12e-01
iid              20    2.440e-03    1.700e-03       1.44    3.17e-03   2.98e-03   1.12e-01
noniid            1    2.031e-02    7.000e-04      29.02    7.18e-03   7.59e-04   1.14e-01
noniid            5    2.031e-02    9.840e-04      20.64    7.18e-03   1.67e-03   1.14e-01
noniid           20    2.031e-02    3.342e-02       0.61    7.18e-03   1.12e-02   1.14e-01
----------------------------------------------------------------------------------------

PREDICTION CHECKS
  P1 rounds: RB <= baseline on both partitions ............ False  (strict improvement somewhere: True)
  P2 variance: frozen Var ratio >= 2x on both partitions .. True  (iid 1114.49x, non-iid 29.02x)
  P3 bias: RB bias << ||vbar|| (unbiasedness preserved) ... True

total runtime: 0.17s
VERDICT: MIXED -- variance reduction + unbiasedness CONFIRMED; round effect partial (see table).
```

## Verdict: MIXED

The estimator-theory core of the proposal is **confirmed**; the practical
convergence prediction is **not**.

### What held (strong positives)

- **P2 -- variance reduction (law of total variance).** At realistic small
  staleness (bank 1 round behind), RB shrinks the frozen-w server-update
  variance by **1114x on IID and 29x on non-IID** -- far beyond the predicted
  >= 2x. The reduction tracks cross-round correlation exactly as derived.
- **P3 -- exact unbiasedness.** RB's frozen-w bias is ~1e-4, an order of
  magnitude *below* the baseline Hajek bias (~3e-3) and tiny vs ||vbar||~0.11.
  The Horvitz-Thompson residual preserves the target, as proved in
  01-derivation.md Section 3.

### What failed / was mixed (honest negatives)

- **P1 -- convergence speedup is NOT uniform, and is opposite in sign to the
  prediction.** RB reaches 95% in **57 vs 62** rounds on IID (1.09x faster) but
  **58 vs 55** on non-IID (0.95x -- *slower*). The testable prediction said the
  effect would be "largest on non-IID"; the measurement shows the *only*
  improvement is on IID and non-IID slightly regresses.

- **The frozen-w variance ratio does NOT translate into proportional round
  savings.** A 1114x variance reduction at gap=1 buys only an 8% round
  reduction. Two reasons, both visible in the data:
  1. **Staleness decay.** A client is resampled on average every K/m=10
     rounds, so the *typical* bank entry is ~10 rounds stale. By gap=20 the
     ratio has collapsed to **1.44x (IID)** and **0.61x (non-IID) -- RB is
     actually worse than baseline**. The huge gap=1 numbers describe a
     freshness regime the real run rarely sits in.
  2. **Cold-start transient.** During the first pass the bank holds b_k=0 for
     never-sampled clients, so RB's baseline under-covers the population and
     behaves like a damped FedAvg with no variance advantage. The toy converges
     in ~60 rounds -- only ~6 average resamples per client -- so a large
     fraction of training happens before the bank is useful.

## Caveats and scope

- **Convex toy, full-batch deterministic local SGD (E=1, B=inf).** Chosen to
  isolate partial-participation variance and make staleness (not minibatch
  noise) the sole driver of the residual -- the cleanest possible test of the
  mechanism. With non-trivial local SGD noise the residual would carry an
  irreducible floor, *lowering* the variance ratios toward more realistic
  values; the gap=20 inversion would likely appear sooner.
- **The 1114x / 29x figures are upper bounds**, not field performance, precisely
  because full-batch SGD gives a zero noise floor. The honest practical takeaway
  is the **gap=20 / non-IID** corner, where RB can *hurt*.
- **Bug found and fixed during development:** an early version divided the HT
  residual by an extra factor of K, which (a) inflated the frozen variance ratio
  to a meaningless ~1e28 and (b) injected a real bias that grew with staleness.
  The corrected HT weight pi_k^{-1}=K/m (no extra /K) restores exact
  unbiasedness -- see 01-derivation.md Section 3 and the frozen_variance /
  run_fedavg residual code.

## Bottom line

The estimator is a legitimate, zero-communication variance-reduction mechanism
with a clean unbiasedness proof and a large, theory-matching variance reduction
**when the bank is fresh**. It is **not** a free convergence win: in this toy
the benefit is marginal on IID and slightly negative on non-IID, because the
bank is typically too stale and cold-starts during the short run. A clean
*partial/negative* result -- the variance theory is right, but it does not buy
the predicted rounds, and notably fails the "largest on non-IID" claim.

## Adversarial verification

Verifier: adversarial re-run on 2026-06-26 with the pinned interpreter
(`communication-efficient-learning-of-deep-networks/.venv/bin/python`).

### Re-run reproduces the reported numbers exactly

Fresh `prototype.py` run output is byte-identical to the recorded stdout:
- M1: iid 62 -> 57 (1.09x), noniid 55 -> 58 (0.95x, slower).
- M2 gap=1: iid var_ratio 1114.49x, noniid 29.02x.
- M2 gap=20: iid 1.44x, noniid 0.61x (RB WORSE on non-IID when too stale).
- M3 bias: RB 1.1e-4 .. 1.1e-2, baseline 3.2e-3 .. 7.2e-3, ||vbar||~0.11.
- Verdict line: MIXED. Reproduced.

### Fairness checks (all PASS)

1. **Identical S_t sequence both arms.** Confirmed by tracing the RNG stream:
   the first rounds' sampled sets are identical; the RB branch's bank refresh
   consumes no RNG, so the sampling sequence and client SGD draws match exactly.
2. **Baseline is canonical FedAvg.** Arm A uses the paper's corrected/Hajek rule
   `sum_{k in S}(n_k/m_t) Delta_k`. Not a strawman.
3. **Convergence delta is the BANK, not the estimator type.** Added a control
   arm: pure Horvitz-Thompson FedAvg (b_k=0, no baseline). It reaches target in
   *exactly* the baseline's rounds (iid 62, noniid 55) -- so the RB win on IID
   (57) and loss on non-IID (58) come from the memory baseline, not from
   switching Hajek->HT. The comparison cleanly isolates the proposed mechanism.
4. **No test-set leakage.** Test set is drawn once, used only for the accuracy
   stopping check; vbar in M2/M3 is computed on train deltas for measurement
   only and never fed back into either algorithm.
5. **E=1,B=None local SGD is deterministic** (max delta diff 5.5e-17 across
   RNG seeds), so frozen-w staleness -- not minibatch noise -- is the sole driver
   of the residual. The author's stated rationale for this choice is honest.

### Claim audit

- **Unbiasedness (P3): CONFIRMED, and proof is sound.** Independent MC with an
  *arbitrary* random stale bank and random W shows RB bias -> 0 as 1/sqrt(N)
  (0.0019 at 20k draws -> 0.0006 at 200k draws), i.e. exactly unbiased for vbar
  for any bank, matching derivation Section 3 (Horvitz-Thompson identity, not
  circular, assumptions stated). Bias stays far below ||vbar||.
- **Variance >=2x once warm (P2): CONFIRMED and ROBUST.** The headline 1114x/29x
  uses gap=1 (best case, but disclosed). Crucially, at the *typical* staleness
  gap = K/m = 10 (the honest operating point the derivation itself names), the
  ratio is still 14.96x (IID) and 6.97x (non-IID) -- both well above 2x with bias
  at noise level. So P2 does not depend on the cherry-picked gap=1.
- **Fewer rounds on BOTH partitions / largest on non-IID: REFUTED, as the author
  already conceded.** Re-run confirms RB is faster on IID (57<62) but *slower* on
  non-IID (58>55). The "largest on non-IID" prediction is contradicted in sign.
  The author does not hide this; findings.md states it plainly.

### Verifier judgment

The re-run reproduces every number, the two arms are genuinely matched (verified
via RNG trace and a b_k=0 control arm), there is no test-set leakage or metric
gaming, and the code measures exactly what the derivation proves. The headline
variance ratios use the most-favorable staleness, but this is fully disclosed,
the verdict is correctly downgraded, and the conclusion survives at the honest
gap=10 regime. The convergence prediction genuinely fails (and is conceded). The
author's MIXED verdict is accurate and, if anything, appropriately self-critical.

**Verifier verdict: MIXED (confirmed).** Variance-reduction theory and exact
unbiasedness hold and reproduce; the convergence/"largest on non-IID" prediction
fails. Matches the author's MIXED.
