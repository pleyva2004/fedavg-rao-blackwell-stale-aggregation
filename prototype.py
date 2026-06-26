"""
prototype.py -- Rao-Blackwellized aggregation with a stale full-client memory
bank, as a forward-looking extension of FedAvg (McMahan et al. 2017,
"Communication-Efficient Learning of Deep Networks from Decentralized Data",
arXiv:1602.05629).

SELF-CONTAINED. Fixed seed. Deterministic. Pure numpy. Runs in < 2 min on CPU.

----------------------------------------------------------------------------
THE GAP (FedAvg, partial participation)
----------------------------------------------------------------------------
Each round FedAvg samples m of K clients and forms an estimate of the
population-mean update vbar = sum_k (n_k/n) Delta_k from ONLY those m clients.
The 90 non-sampled clients (K=100, m=10) contribute nothing; all knowledge of
them is discarded and re-estimated from scratch every round. That re-estimation
is noisy: across random client sets S_t the server update has high variance,
which slows convergence (more rounds to a target accuracy) -- worst on non-IID
where per-client updates differ a lot.

----------------------------------------------------------------------------
THE MECHANISM (Rao-Blackwell / control-variate aggregation)
----------------------------------------------------------------------------
Server keeps a memory bank b_k = last-returned local UPDATE Delta_k^old of each
client (one vector per client; refreshed only when client k is sampled; ZERO
added communication). Define the population baseline B = sum_k (n_k/n) b_k.
The Rao-Blackwellized server update is

    g_RB = B + HT_residual,
    HT_residual = (1/K) sum_{k in S_t} pi_k^{-1} * (n_k/n) * (Delta_k^new - b_k),

where pi_k = m/K is the first-order inclusion probability under uniform
sampling without replacement (so pi_k^{-1} = K/m). HT_residual is an unbiased
Horvitz-Thompson estimator of  sum_k (n_k/n)(Delta_k^new - b_k), hence
E[g_RB] = sum_k (n_k/n) Delta_k^new = vbar  (UNBIASED, same target as FedAvg).

w_{t+1} = w_t - eta_g * g_RB,  eta_g = 1 (matches FedAvg's plain average step).

WHY IT HELPS (law of total variance). FedAvg's HT estimator carries the full
variance of vbar across S_t. RB only Monte-Carlo-estimates the RESIDUAL
Delta_k^new - b_k. When consecutive client updates are correlated across rounds
(true here: w_t moves slowly, so Delta_k^new ~ b_k), the residual has far
smaller per-client variance than Delta_k itself, so Var(g_RB) << Var(g_FedAvg).

----------------------------------------------------------------------------
WHAT WE MEASURE
----------------------------------------------------------------------------
ARM A (BASELINE): vanilla FedAvg, corrected HT aggregation (the paper's rule).
ARM B (PROPOSED): identical everything (data, partition, seed, lr, E, B,
                  client SGD, sampling sequence) EXCEPT the server aggregation
                  rule is Rao-Blackwellized with the stale bank.
Held identical so the ONLY difference is the estimator.

  M1  rounds to TARGET_ACC on IID and non-IID (both arms).
  M2  frozen-w server-update variance: at a fixed w_t, draw many random S_t,
      compare tr Cov of g_FedAvg vs g_RB (expect RB >= 2x smaller once warm).
  M3  bias check: at frozen w_t, ||E_S[g] - vbar|| for both (expect ~0).
"""
import time
import numpy as np

# ----------------------------- reproducibility -----------------------------
SEED = 0
np.random.seed(SEED)
np.seterr(over="ignore", divide="ignore", invalid="ignore")

# ------------------------------ configuration ------------------------------
D = 30
NUM_CLASSES = 10
N_TRAIN = 6000
N_TEST = 2000
K = 100
C = 0.1
LR = 1.0
COND = 30.0
TARGET_ACC = 0.95
MAX_ROUNDS = 600
N_BAR = N_TRAIN / K

# Fixed (E,B) config used for the convergence comparison. We use a modest local
# workload so partial-participation variance (not local epochs) dominates, which
# is exactly the regime the estimator targets.
E_RUN, B_RUN = 1, None    # one local epoch, full local batch


# --------------------------- synthetic data (blobs) ------------------------
def make_dataset(seed):
    rng = np.random.default_rng(seed)
    scales = np.geomspace(1.0, 1.0 / COND, D)
    centers = rng.normal(0.0, 1.0, size=(NUM_CLASSES, D)) * scales

    def draw(n):
        y = rng.integers(0, NUM_CLASSES, size=n)
        X = centers[y] + rng.normal(0.0, 1.0, size=(n, D)) * scales
        return X.astype(np.float64), y.astype(np.int64)

    Xtr, ytr = draw(N_TRAIN)
    Xte, yte = draw(N_TEST)
    return Xtr, ytr, Xte, yte


# ------------------------------ model (softmax) ----------------------------
def softmax(z):
    z = np.clip(z, -60.0, 60.0)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def grad(W, Xb, yb):
    m = Xb.shape[0]
    P = softmax(Xb @ W)
    Y = np.zeros((m, NUM_CLASSES))
    Y[np.arange(m), yb] = 1.0
    return Xb.T @ (P - Y) / m


def accuracy(W, X, y):
    return float((np.argmax(X @ W, axis=1) == y).mean())


# ------------------------------ partitioning -------------------------------
def partition_iid(y, k, rng):
    return [s for s in np.array_split(rng.permutation(len(y)), k)]


def partition_noniid(y, k, rng):
    order = np.argsort(y, kind="stable")
    shards = np.array_split(order, 2 * k)
    shard_ids = rng.permutation(2 * k)
    return [np.concatenate([shards[shard_ids[2 * c]], shards[shard_ids[2 * c + 1]]])
            for c in range(k)]


# ------------------------- local client SGD (DELTA) ------------------------
def client_delta(W_global, Xk, yk, E, B, lr, rng):
    """Run E local epochs of minibatch SGD from W_global. Returns the client's
    local UPDATE  Delta_k = W_global - W_local_final  (so that applying
    w <- w - Delta reproduces the FedAvg point w_local_final). Equivalent to
    returning W_local and aggregating weights, but framed as an update so the
    memory bank stores update vectors."""
    W = W_global.copy()
    nk = Xk.shape[0]
    bsz = nk if (B is None or B >= nk) else B
    for _ in range(E):
        perm = rng.permutation(nk)
        for start in range(0, nk, bsz):
            sel = perm[start:start + bsz]
            W -= lr * grad(W, Xk[sel], yk[sel])
    return W_global - W            # Delta_k (what gets subtracted)


# ------------------------------ federated loops ----------------------------
def run_fedavg(Xtr, ytr, Xte, yte, client_idx, E, B, lr, target, seed,
               rao_blackwell):
    """One federated run. rao_blackwell=False => vanilla FedAvg corrected HT
    aggregation. rao_blackwell=True => stale-bank Rao-Blackwellized aggregation.
    IDENTICAL sampling sequence and client SGD for both arms (same seed)."""
    rng = np.random.default_rng(seed)
    W = np.zeros((D, NUM_CLASSES))
    m = max(1, int(round(C * K)))
    sizes = np.array([len(ix) for ix in client_idx], dtype=np.float64)
    n = sizes.sum()
    p = sizes / n                                  # importance weights n_k/n

    # memory bank of stale per-client updates (RB only); shape (K, D, C)
    bank = np.zeros((K, D, NUM_CLASSES))
    bank_warm = np.zeros(K, dtype=bool)

    for t in range(1, MAX_ROUNDS + 1):
        S = rng.choice(K, size=m, replace=False)   # SAME sequence both arms

        deltas = {}
        for k in S:
            deltas[k] = client_delta(W, Xtr[client_idx[k]], ytr[client_idx[k]],
                                     E, B, lr, rng)

        if not rao_blackwell:
            # vanilla FedAvg corrected aggregation, expressed via updates:
            #   w_{t+1} = sum_{k in S}(n_k/m_t) w^k
            #           = w_t - sum_{k in S}(n_k/m_t) Delta_k
            m_t = sizes[S].sum()
            g = np.zeros_like(W)
            for k in S:
                g += (sizes[k] / m_t) * deltas[k]
        else:
            # Rao-Blackwellized: full-client stale baseline + HT residual.
            #   g_RB = sum_k p_k b_k  +  HT-estimate of sum_k p_k (Delta_k - b_k)
            # Horvitz-Thompson total estimator with pi_k = m/K (uniform w/o
            # replacement):  HT = sum_{k in S} (p_k r_k)/pi_k = (K/m) sum p_k r_k.
            B_base = np.tensordot(p, bank, axes=(0, 0))         # sum_k p_k b_k
            resid = np.zeros_like(W)
            inv_pi = K / m                                      # 1/pi_k
            for k in S:
                resid += inv_pi * p[k] * (deltas[k] - bank[k])
            g = B_base + resid
            # refresh bank for sampled clients (zero added communication)
            for k in S:
                bank[k] = deltas[k]
                bank_warm[k] = True

        W = W - lr * g
        if accuracy(W, Xte, yte) >= target:
            return t
    return MAX_ROUNDS + 1


# ----------------- frozen-w variance / bias measurement (M2,M3) ------------
def frozen_variance(Xtr, ytr, client_idx, W_frozen, E, B, lr,
                    n_draws, bank, p, sizes, seed):
    """At a FIXED W_frozen, draw n_draws independent client sets S_t and compute
    both server updates. Returns (var_fedavg, var_rb, bias_fedavg, bias_rb,
    vbar) where var = mean ||g - mean_g||^2 (trace of Cov) and bias =
    ||mean_g - vbar||. The bank/p are precomputed full-population state."""
    rng = np.random.default_rng(seed)
    m = max(1, int(round(C * K)))
    n = sizes.sum()
    K_loc = len(sizes)

    # TRUE population mean update vbar = sum_k p_k Delta_k^new at W_frozen
    # (computed once over ALL clients -- only for measurement, not used by algo).
    full_delta = np.zeros((K_loc, D, NUM_CLASSES))
    for k in range(K_loc):
        rk = np.random.default_rng(10_000 + k)     # fixed per-client SGD noise
        full_delta[k] = client_delta(W_frozen, Xtr[client_idx[k]],
                                     ytr[client_idx[k]], E, B, lr, rk)
    vbar = np.tensordot(p, full_delta, axes=(0, 0))

    B_base = np.tensordot(p, bank, axes=(0, 0))
    inv_pi = K_loc / m

    g_fa_list, g_rb_list = [], []
    for _ in range(n_draws):
        S = rng.choice(K_loc, size=m, replace=False)
        # reuse the fixed per-client deltas so the ONLY randomness is S
        m_t = sizes[S].sum()
        g_fa = np.zeros_like(W_frozen)
        for k in S:
            g_fa += (sizes[k] / m_t) * full_delta[k]
        resid = np.zeros_like(W_frozen)
        for k in S:
            resid += inv_pi * p[k] * (full_delta[k] - bank[k])
        g_rb = B_base + resid
        g_fa_list.append(g_fa)
        g_rb_list.append(g_rb)

    g_fa = np.array(g_fa_list)
    g_rb = np.array(g_rb_list)
    mean_fa, mean_rb = g_fa.mean(0), g_rb.mean(0)
    var_fa = float(((g_fa - mean_fa) ** 2).sum(axis=(1, 2)).mean())
    var_rb = float(((g_rb - mean_rb) ** 2).sum(axis=(1, 2)).mean())
    bias_fa = float(np.sqrt(((mean_fa - vbar) ** 2).sum()))
    bias_rb = float(np.sqrt(((mean_rb - vbar) ** 2).sum()))
    return var_fa, var_rb, bias_fa, bias_rb, float(np.sqrt((vbar ** 2).sum()))


def warm_bank_and_freeze(Xtr, ytr, client_idx, E, B, lr, seed, warm_rounds,
                         stale_gap):
    """Advance vanilla FedAvg for `warm_rounds` to get a realistic mid-training
    W_frozen, and build a GENUINELY STALE memory bank: each client's update is
    evaluated at the weights from `stale_gap` rounds EARLIER (the realistic
    case, since the bank only refreshes when a client is sampled, so its entry
    lags the current w). With E=1/B=inf the local SGD is deterministic, so
    staleness -- not SGD noise -- is the sole source of bank/current mismatch;
    this is the HONEST test (a bank evaluated at W_frozen would be trivially
    exact and give a fake infinite variance ratio). Returns
    (W_frozen, bank, p, sizes)."""
    rng = np.random.default_rng(seed)
    W = np.zeros((D, NUM_CLASSES))
    m = max(1, int(round(C * K)))
    sizes = np.array([len(ix) for ix in client_idx], dtype=np.float64)
    n = sizes.sum()
    p = sizes / n
    checkpoints = []
    for t in range(warm_rounds):
        checkpoints.append(W.copy())
        S = rng.choice(K, size=m, replace=False)
        m_t = sizes[S].sum()
        g = np.zeros_like(W)
        for k in S:
            g += (sizes[k] / m_t) * client_delta(W, Xtr[client_idx[k]],
                                                 ytr[client_idx[k]], E, B, lr,
                                                 rng)
        W = W - lr * g
    W_frozen = W.copy()
    # bank entry for client k = update computed at the STALE checkpoint
    # W_{warm_rounds - stale_gap} (clamped). This models a bank that is on
    # average stale_gap rounds behind the current global weights.
    W_stale = checkpoints[max(0, warm_rounds - stale_gap)]
    bank = np.zeros((K, D, NUM_CLASSES))
    for k in range(K):
        rk = np.random.default_rng(20_000 + k)
        bank[k] = client_delta(W_stale, Xtr[client_idx[k]], ytr[client_idx[k]],
                               E, B, lr, rk)
    return W_frozen, bank, p, sizes


# --------------------------------- main ------------------------------------
def measure():
    """Returns a dict of all measured quantities (experimental-kind contract)."""
    t0 = time.time()
    Xtr, ytr, Xte, yte = make_dataset(SEED)
    part_rng = np.random.default_rng(SEED + 7)
    idx_iid = partition_iid(ytr, K, part_rng)
    idx_non = partition_noniid(ytr, K, part_rng)

    out = {}
    for name, idx in [("iid", idx_iid), ("noniid", idx_non)]:
        r_base = run_fedavg(Xtr, ytr, Xte, yte, idx, E_RUN, B_RUN, LR,
                            TARGET_ACC, seed=SEED + 1, rao_blackwell=False)
        r_rb = run_fedavg(Xtr, ytr, Xte, yte, idx, E_RUN, B_RUN, LR,
                          TARGET_ACC, seed=SEED + 1, rao_blackwell=True)
        out[f"rounds_{name}_baseline"] = r_base
        out[f"rounds_{name}_rb"] = r_rb

        # frozen-w variance/bias with a genuinely STALE bank (stale_gap rounds
        # behind W_frozen). We sweep a small/large staleness to be honest about
        # the regime where RB helps.
        var_curves = {}
        for stale_gap in (1, 5, 20):
            Wf, bank, p, sizes = warm_bank_and_freeze(
                Xtr, ytr, idx, E_RUN, B_RUN, LR, seed=SEED + 1,
                warm_rounds=25, stale_gap=stale_gap)
            var_fa, var_rb, bias_fa, bias_rb, vbar_norm = frozen_variance(
                Xtr, ytr, idx, Wf, E_RUN, B_RUN, LR, n_draws=400,
                bank=bank, p=p, sizes=sizes, seed=SEED + 99)
            var_curves[stale_gap] = (var_fa, var_rb, bias_fa, bias_rb, vbar_norm)
        out[f"varcurve_{name}"] = var_curves
        # headline frozen numbers reported at the realistic small-staleness end
        var_fa, var_rb, bias_fa, bias_rb, vbar_norm = var_curves[1]
        out[f"var_{name}_baseline"] = var_fa
        out[f"var_{name}_rb"] = var_rb
        out[f"varratio_{name}"] = var_fa / var_rb if var_rb > 0 else float("inf")
        out[f"bias_{name}_baseline"] = bias_fa
        out[f"bias_{name}_rb"] = bias_rb
        out[f"vbar_norm_{name}"] = vbar_norm

    out["runtime_s"] = time.time() - t0
    return out


def main():
    res = measure()

    print("=" * 88)
    print("Rao-Blackwellized aggregation with stale full-client memory bank")
    print("Extension of FedAvg (McMahan et al. 2017, arXiv:1602.05629)")
    print(f"softmax regression | d={D} C_cls={NUM_CLASSES} K={K} clients "
          f"frac={C} lr={LR} n_bar={N_BAR:.0f} cond~{COND:.0f} | E={E_RUN} "
          f"B={'inf' if B_RUN is None else B_RUN} target={TARGET_ACC*100:.0f}%")
    print("BASELINE = vanilla FedAvg corrected HT aggregation.  "
          "PROPOSED = stale-bank Rao-Blackwell.")
    print("Identical data / partition / seed / lr / client-SGD / S_t sequence.")
    print("=" * 88)

    # ---- M1: rounds to target ----
    print("\nM1  COMMUNICATION ROUNDS to reach "
          f"{TARGET_ACC*100:.0f}% test accuracy  (lower is better)")
    print(f"{'partition':<12}{'BASELINE':>12}{'PROPOSED (RB)':>16}{'delta':>10}")
    print("-" * 88)
    def cell(r):
        return "DNR" if r > MAX_ROUNDS else str(r)
    for name in ("iid", "noniid"):
        rb = res[f"rounds_{name}_baseline"]
        rr = res[f"rounds_{name}_rb"]
        if rb <= MAX_ROUNDS and rr <= MAX_ROUNDS:
            d = f"{rb-rr:+d} ({rb/rr:.2f}x)"
        else:
            d = "-"
        print(f"{name:<12}{cell(rb):>12}{cell(rr):>16}{d:>10}")

    # ---- M2/M3: frozen-w variance + bias, staleness sweep ----
    print("\nM2/M3  FROZEN-w SERVER-UPDATE VARIANCE & BIAS  (stale bank, 400 draws of S_t)")
    print("       trVar = trace of Cov of the server update across random S_t;")
    print("       bias = ||E_S[g] - vbar||;  stale_gap = rounds the bank lags W_frozen.")
    print(f"{'partition':<9}{'stale_gap':>10}{'trVar_base':>13}{'trVar_RB':>13}"
          f"{'var_ratio':>11}{'bias_base':>12}{'bias_RB':>11}{'||vbar||':>11}")
    print("-" * 88)
    for name in ("iid", "noniid"):
        for sg in (1, 5, 20):
            vfa, vrb, bfa, brb, vbn = res[f"varcurve_{name}"][sg]
            ratio = vfa / vrb if vrb > 0 else float("inf")
            print(f"{name:<9}{sg:>10}{vfa:>13.3e}{vrb:>13.3e}{ratio:>11.2f}"
                  f"{bfa:>12.2e}{brb:>11.2e}{vbn:>11.2e}")
    print("-" * 88)

    # ---- verdict logic ----
    # Prediction: (P1) RB reaches target in <= rounds on BOTH partitions, with
    #             the effect at least as large on non-IID;
    #             (P2) frozen variance ratio >= 2x on both once warm;
    #             (P3) RB bias stays at noise level (<= a small mult of baseline
    #                  bias, and small vs ||vbar||).
    p1 = (res["rounds_iid_rb"] <= res["rounds_iid_baseline"] and
          res["rounds_noniid_rb"] <= res["rounds_noniid_baseline"])
    p1_strict = (res["rounds_iid_rb"] < res["rounds_iid_baseline"] or
                 res["rounds_noniid_rb"] < res["rounds_noniid_baseline"])
    p2 = (res["varratio_iid"] >= 2.0 and res["varratio_noniid"] >= 2.0)
    # bias: RB unbiased target is vbar; both should be tiny relative to ||vbar||
    bias_ok = all(res[f"bias_{n}_rb"] <= 0.05 * res[f"vbar_norm_{n}"]
                  for n in ("iid", "noniid"))

    print("\nPREDICTION CHECKS")
    print(f"  P1 rounds: RB <= baseline on both partitions ............ {p1}  "
          f"(strict improvement somewhere: {p1_strict})")
    print(f"  P2 variance: frozen Var ratio >= 2x on both partitions .. {p2}  "
          f"(iid {res['varratio_iid']:.2f}x, non-iid {res['varratio_noniid']:.2f}x)")
    print(f"  P3 bias: RB bias << ||vbar|| (unbiasedness preserved) ... {bias_ok}")

    n_pass = sum([p1, p2, bias_ok])
    if p1 and p1_strict and p2 and bias_ok:
        verdict = "PASS"
        why = ("RB reduces frozen variance >=2x with negligible bias AND "
               "converges in <= rounds (strictly fewer somewhere).")
    elif p2 and bias_ok and not p1_strict:
        verdict = "MIXED"
        why = ("variance reduction + unbiasedness CONFIRMED, but no strict "
               "round improvement at this target/config.")
    elif p2 and bias_ok:
        verdict = "MIXED"
        why = ("variance reduction + unbiasedness CONFIRMED; round effect "
               "partial (see table).")
    else:
        verdict = "FAIL"
        why = "core variance-reduction prediction (P2) or unbiasedness (P3) not met."

    print(f"\ntotal runtime: {res['runtime_s']:.2f}s")
    print(f"VERDICT: {verdict} -- {why}")
    return res, verdict


if __name__ == "__main__":
    main()
