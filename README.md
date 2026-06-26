# Rao-Blackwellized FedAvg aggregation with a stale full-client memory bank

[![Render LaTeX](https://github.com/pleyva2004/fedavg-rao-blackwell-stale-aggregation/actions/workflows/render.yml/badge.svg)](https://github.com/pleyva2004/fedavg-rao-blackwell-stale-aggregation/actions/workflows/render.yml)

> A forward-looking mathematical extension to **FedAvg** ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)). Companion to the [parent study](https://github.com/pleyva2004/communication-efficient-learning-of-deep-networks).

A forward-looking, estimation-theory extension of **FedAvg** (McMahan et al.
2017, *Communication-Efficient Learning of Deep Networks from Decentralized
Data*, [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)). Self-contained;
runs in well under a minute on CPU.

## The FedAvg gap

Each round FedAvg samples $m$ of $K$ clients and estimates the population-mean
update $\bar v=\sum_k \frac{n_k}{n}\Delta_k$ from those $m$ clients **only**.
With $K=100,\ m=10$ it throws away all information about the other 90 clients
and re-estimates the whole population from scratch every round. That sampling
estimator has high variance, which slows convergence.

## The mechanism

Keep a server-side **memory bank** $b_k$ = each client's last-returned update
(one vector/client, refreshed only when sampled — **zero added
communication**). Aggregate as a Rao-Blackwell / control-variate estimator:

$$g^{\text{RB}} \;=\; \underbrace{\sum_{k=1}^{K}\tfrac{n_k}{n}\,b_k}_{\text{full-client baseline (memory)}}
\;+\; \underbrace{\sum_{k\in S}\tfrac{K}{m}\,\tfrac{n_k}{n}\,(\Delta_k-b_k)}_{\text{HT estimate of the residual}}, \qquad w_{t+1}=w_t-g^{\text{RB}}.$$

The baseline covers **all** $K$ clients deterministically; only the **residual**
$\Delta_k-b_k$ is Monte-Carlo estimated over the $m$ sampled clients. Because
$w_t$ moves slowly, $b_k\approx\Delta_k$, so the residual is tiny and the
estimator's variance collapses — while staying **exactly unbiased** (the
Horvitz–Thompson residual fixes the size correction). See `01-derivation.md`.

## The math result

- **Unbiased for any bank** (fresh or stale): $\mathbb E_S[g^{\text{RB}}]=\bar v$,
  the same target as FedAvg. The bank moves variance, never the mean.
- **Law of total variance:** RB pays only the *residual* variance
  $\mathbb E[\operatorname{Var}(g\mid \text{bank})]$ and removes the part
  *explained* by the full-population baseline. Reduction grows with the
  cross-round correlation between $\Delta_k$ and $b_k$, and **decays with bank
  staleness** (can invert once too stale).

## The MEASURED result (this repo, real stdout)

Softmax-regression toy, $K=100$, $C=0.1$, $E=1$, $B=\infty$, target 95% acc,
both arms share data / partition / seed / lr / client-SGD / sampling sequence.

| metric | IID | non-IID |
|---|---|---|
| rounds to 95%: BASELINE → RB | 62 → **57** (1.09x faster) | 55 → 58 (0.95x, slower) |
| frozen-$w$ variance ratio (bank 1 round stale) | **1114x** smaller | **29x** smaller |
| frozen-$w$ variance ratio (bank 20 rounds stale) | 1.4x smaller | **0.6x — RB worse** |
| RB bias / $\|\bar v\|$ (unbiasedness) | $\sim10^{-3}$ ✓ | $\sim10^{-2}$ ✓ |

**Verdict: MIXED.** The variance-reduction theory is confirmed decisively at
realistic staleness, and exact unbiasedness holds. But the predicted *uniform*
convergence speedup does **not** materialize: RB helps on IID (1.09x) and is
slightly slower on non-IID (0.95x) — the opposite of the prediction that the
effect would be largest on non-IID. The frozen-$w$ table explains why: at the
typical staleness ($\approx K/m=10$ rounds) the variance edge has already
shrunk, and a stale bank can even hurt on non-IID. Honest negatives in
`findings.md`.

## How to run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python prototype.py
```

Prints the M1 (rounds) and M2/M3 (frozen-$w$ variance + bias) tables and a final
`VERDICT:` line. Deterministic (fixed seed).

## Files

- `metadata.json` — provenance.
- `01-derivation.md` — rigorous derivation (FedAvg update → RB estimator →
  unbiasedness → variance reduction → relation to the heterogeneity term).
- `prototype.py` — self-contained baseline-vs-proposed harness + `measure()`.
- `findings.md` — measured numbers, verdict, caveats.
- `requirements.txt` — numpy only.
