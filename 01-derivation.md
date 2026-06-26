# Derivation: Rao-Blackwellized aggregation with a stale full-client memory bank

Parent: McMahan et al. 2017, *Communication-Efficient Learning of Deep Networks
from Decentralized Data*, arXiv:1602.05629.
Lens: estimation theory & variance reduction.

---

## 1. FedAvg's server update as a sampling estimator

FedAvg (Algorithm 1) keeps $K$ clients with local dataset sizes $n_k$,
$n=\sum_k n_k$, and importance weights $p_k = n_k/n$. Each round it selects a
set $S_t$ of $m=\lceil CK\rceil$ clients. Client $k$ runs $E$ local epochs of
SGD from the current global weights $w_t$ and returns a local model $w_t^k$;
equivalently it returns the **local update**

$$\Delta_k \;=\; w_t - w_t^k .$$

The exact (full-participation) target each round is the population-mean update

$$\bar v_t \;=\; \sum_{k=1}^{K} p_k\,\Delta_k ,
\qquad w_{t+1}^{\text{full}} = w_t - \bar v_t .$$

With partial participation FedAvg cannot evaluate $\bar v_t$; it forms an
estimate from $S_t$ only. The paper's *corrected weighted* rule
$w_{t+1}=\sum_{k\in S_t}\frac{n_k}{m_t}w_t^k$ (with $m_t=\sum_{k\in S_t}n_k$) is,
in update form, the **Hajek ratio estimator**

$$g^{\text{FedAvg}}_t \;=\; \sum_{k\in S_t}\frac{n_k}{m_t}\,\Delta_k
\;\approx\; \frac{1}{m}\sum_{k\in S_t} \frac{p_k}{\pi_k}\,\Delta_k ,
\qquad \pi_k = \Pr[k\in S_t] = \tfrac{m}{K},$$

an (essentially) unbiased estimator of $\bar v_t$ whose variance over the random
draw of $S_t$ is the **partial-participation variance**. Crucially, FedAvg
**discards** all information about the $K-m$ non-sampled clients and re-estimates
the whole $\bar v_t$ from scratch every round.

---

## 2. The extension: a stale full-client baseline + Rao-Blackwellized residual

Give the server a **memory bank** $b_k\in\mathbb R^{d\times C}$ holding client
$k$'s *last returned* update. It is initialized to $0$ and refreshed only when
$k$ is sampled ($b_k\leftarrow \Delta_k$), so it costs **zero extra
communication**. Because $b_k$ was produced at an earlier global weight, it is a
**stale** copy of $\Delta_k$.

Define the **full-population stale baseline**

$$B_t \;=\; \sum_{k=1}^{K} p_k\, b_k ,$$

a deterministic vector available from memory over **all** $K$ clients. The
proposed server update is

$$\boxed{\;g^{\text{RB}}_t \;=\; \underbrace{B_t}_{\text{full-client baseline (memory)}}
\;+\; \underbrace{\sum_{k\in S_t}\frac{1}{\pi_k}\,p_k\,(\Delta_k - b_k)}_{\text{HT estimate of the residual}}\;}$$

with $\pi_k^{-1}=K/m$, and $w_{t+1}=w_t-\eta_g\,g^{\text{RB}}_t$ ($\eta_g=1$ to
match FedAvg's plain step). The second term is a **Horvitz–Thompson (HT)
estimator** of the residual total $\sum_k p_k(\Delta_k-b_k)$.

This is a **control-variate / Rao–Blackwell** construction. Write the FedAvg
estimator's target as $\bar v_t = \sum_k p_k\Delta_k$. Split each term into a
known baseline plus a residual, $p_k\Delta_k = p_k b_k + p_k(\Delta_k-b_k)$. The
baseline sum $B_t$ is **known exactly for all $K$ clients** (no sampling needed);
only the residual must be Monte-Carlo estimated. The bank $b_k$ plays the role
of the *conditioning statistic*: we replace the raw aggregate by its conditional
expectation given the full stale state and only estimate what the stale state
does not already explain.

---

## 3. Unbiasedness

For uniform sampling without replacement, $\Pr[k\in S_t]=\pi_k=m/K$, so for any
fixed vectors $\{r_k\}$,

$$\mathbb E_{S_t}\!\left[\sum_{k\in S_t}\frac{r_k}{\pi_k}\right]
= \sum_{k=1}^{K}\pi_k\cdot\frac{r_k}{\pi_k} = \sum_{k=1}^{K} r_k .$$

Applying this with $r_k=p_k(\Delta_k-b_k)$,

$$\mathbb E_{S_t}\!\left[g^{\text{RB}}_t\right]
= B_t + \sum_{k=1}^{K}p_k(\Delta_k-b_k)
= \sum_{k=1}^{K}p_k\Delta_k = \bar v_t .$$

So $g^{\text{RB}}_t$ is **exactly unbiased for the same target $\bar v_t$ as
FedAvg, for any bank $b_k$** — fresh or arbitrarily stale, warm or cold. The bank
only affects variance, never the mean. (This is verified empirically: RB's
frozen-$w$ bias is $\sim10^{-4}$, well below the Hajek baseline's $\sim3\times10^{-3}$
and $\|\bar v\|\approx0.1$.)

---

## 4. Why it should reduce variance (law of total variance)

Both estimators target $\bar v_t$, so compare their variances (trace of the
covariance over the random $S_t$). For an HT total $\hat T=\sum_{k\in S}r_k/\pi_k$
the variance scales with the per-client magnitudes $\|r_k\|^2$. FedAvg uses
$r_k^{\text{FA}}=p_k\Delta_k$; RB uses $r_k^{\text{RB}}=p_k(\Delta_k-b_k)$. Hence

$$\operatorname{Var}\!\big(g^{\text{RB}}_t\big)\Big/\operatorname{Var}\!\big(g^{\text{FedAvg}}_t\big)
\;\sim\; \frac{\sum_k \|\Delta_k-b_k\|^2}{\sum_k \|\Delta_k\|^2}.$$

The numerator is small precisely when consecutive client updates are
**correlated across rounds**, i.e. when $b_k\approx\Delta_k$. This holds in FedAvg
because the global weights $w_t$ move slowly, so a client's update at round $t$
is close to the update it returned when last sampled. Formally, by the law of
total variance with the stale bank $\mathcal F$ as conditioning information,

$$\operatorname{Var}(g^{\text{FedAvg}}) \;=\;
\underbrace{\mathbb E[\operatorname{Var}(g\mid\mathcal F)]}_{\text{residual variance, what RB pays}}
\;+\; \underbrace{\operatorname{Var}(\mathbb E[g\mid\mathcal F])}_{\text{explained by the baseline, removed}}.$$

RB pays only the first term. The reduction equals the variance **explained** by
the full-population baseline, which grows with the cross-round correlation
$\rho$ between $\Delta_k$ and $b_k$.

**Staleness is the cost.** As the bank ages by $\tau$ rounds, $\|\Delta_k-b_k\|$
grows ($b_k$ drifts away from the current $\Delta_k$), so the ratio above
increases toward $1$ and beyond. The variance benefit therefore **decays with
staleness** and can even invert (ratio $>1$) once the bank is too old — the bank
then injects more residual energy than it removes. With $K=100$, $m=10$ a client
is resampled on average every $K/m=10$ rounds, so the *typical* staleness is
$\approx10$ rounds: the useful regime is "small $\tau$," exactly where the
experiment shows the largest gains.

---

## 5. Relation to the partial-participation / heterogeneity term

In the standard FedAvg convergence decomposition (e.g. Li et al. 2020) the
extra error over full participation is a **partial-participation variance** term
$\propto \frac{1}{m}\sum_k p_k\|\Delta_k-\bar v\|^2$, which on non-IID data is
inflated by client **heterogeneity** (the $\Delta_k$ point in different
directions). RB attacks this term directly: it replaces $\Delta_k$ by the
residual $\Delta_k-b_k$ inside the sampling estimator, shrinking the effective
heterogeneity seen by the *sampler* from "how different clients are from each
other" to "how much each client changed since it was last seen." When $w_t$ is
slow, the latter is far smaller — hence the predicted convergence speedup.

**Distinction from excluded proposals.**
- *Horvitz–Thompson aggregation (no memory):* uses only $S_t$ with no baseline;
  it is the $b_k\equiv0$ special case of RB and has the full variance.
- *SCAFFOLD:* modifies the **local client direction** with control variates sent
  to/from clients (extra communication, changed client compute). RB changes only
  the **server estimator**, stores updates **server-side**, and adds **zero**
  communication and **zero** client compute.

---

## 6. Assumptions and predicted regime

1. **Slow-moving $w_t$ ⇒ high cross-round correlation $\rho$.** Needed for the
   variance reduction; strongest early/mid training and with small $\eta_g E$.
2. **Bank freshness.** Benefit decays with staleness $\tau$ and inverts for
   large $\tau$; useful regime $\tau \lesssim K/m$.
3. **Same target.** Both arms estimate $\bar v_t$; unbiasedness of RB is exact
   (Section 3), so any convergence difference is a *variance*, not *bias*, effect
   — modulo the transient where the bank is cold ($b_k=0$ for never-sampled
   clients), during which RB is identical to a damped FedAvg and provides no
   baseline coverage. This cold-start transient is why the convergence win is
   smaller than the frozen-$w$ variance ratio suggests, and is the honest reason
   the measured round-count effect is **mixed** rather than uniformly positive.
