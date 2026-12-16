import math

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import ndtri
from scipy.stats import rankdata

ADAPT_START = 200
CHOL_EVERY = 50
TARGET_ACC = 0.234
MIX_EPS = 0.05
OVERDISPERSE = 2.0
MODE_GAP = 10.0
X_BOUND = 30.0
LBFGS = {"ftol": 0.0, "gtol": 1e-5, "maxiter": 2000}


def prior_arrays(names, prior):
    kind = np.array([0 if prior[n][0] == "gamma" else 1 for n in names], dtype=np.int64)
    pa = np.array([prior[n][1] for n in names], dtype=np.float64)
    pb = np.array([prior[n][2] for n in names], dtype=np.float64)
    return kind, pa, pb


def x_from_theta(names, prior, values):
    kind = prior_arrays(names, prior)[0]
    return np.array([math.log(v) if k == 0 else math.log(v / (1.0 - v)) for v, k in zip(values, kind)])


@njit(cache=True, error_model="numpy")
def to_theta(x, kind):
    th = np.empty(x.size)
    for j in range(x.size):
        th[j] = math.exp(x[j]) if kind[j] == 0 else 1.0 / (1.0 + math.exp(-x[j]))
    return th


@njit(cache=True, error_model="numpy")
def log_prior_jac(th, x, kind, pa, pb):
    lp = 0.0
    for j in range(th.size):
        if kind[j] == 0:
            lp += x[j] + pa[j] * math.log(pb[j]) - math.lgamma(pa[j]) + (pa[j] - 1.0) * math.log(th[j]) - pb[j] * th[j]
        else:
            lt, l1t = math.log(th[j]), math.log1p(-th[j])
            lp += lt + l1t + math.lgamma(pa[j] + pb[j]) - math.lgamma(pa[j]) - math.lgamma(pb[j]) \
                + (pa[j] - 1.0) * lt + (pb[j] - 1.0) * l1t
    return lp


@njit(error_model="numpy")
def log_target(ll, data, x, kind, pa, pb):
    th = to_theta(x, kind)
    return ll(th, data) + log_prior_jac(th, x, kind, pa, pb)


@njit(error_model="numpy")
def am_chain(ll, data, kind, pa, pb, x0, L0, n_iter, n_burn, thin, seed):
    np.random.seed(seed)
    d = x0.size
    x = x0.copy()
    th = to_theta(x, kind)
    cur_ll = ll(th, data)
    cur = cur_ll + log_prior_jac(th, x, kind, pa, pb)
    if not math.isfinite(cur):
        cur = -math.inf
    L = L0.copy()
    mean = x.copy()
    M2 = np.zeros((d, d))
    log_s = 0.0
    sd0 = 0.1 / math.sqrt(d)
    n_keep = (n_iter - n_burn) // thin
    out = np.empty((n_keep, d))
    lls = np.empty(n_keep)
    acc = 0
    z = np.empty(d)
    prop = np.empty(d)
    w0 = 0
    for it in range(n_iter):
        if it == n_burn // 2:
            w0 = it
            mean[:] = x
            M2[:] = 0.0
        for j in range(d):
            z[j] = np.random.standard_normal()
        if np.random.random() < MIX_EPS:
            for j in range(d):
                prop[j] = x[j] + sd0 * z[j]
        else:
            s = math.exp(log_s)
            for j in range(d):
                v = 0.0
                for k in range(j + 1):
                    v += L[j, k] * z[k]
                prop[j] = x[j] + s * v
        th = to_theta(prop, kind)
        new_ll = ll(th, data)
        new = new_ll + log_prior_jac(th, prop, kind, pa, pb)
        if not math.isfinite(new):
            new = -math.inf
        a = new - cur
        ok = math.log(np.random.random()) < a
        if ok:
            x[:] = prop
            cur = new
            cur_ll = new_ll
        if it < n_burn:
            n = it - w0 + 1.0
            delta = x - mean
            mean += delta / n
            M2 += np.outer(delta, x - mean)
            log_s += ((1.0 if a >= 0.0 else math.exp(a)) - TARGET_ACC) / n ** 0.6
            if n >= ADAPT_START and int(n) % CHOL_EVERY == 0:
                L = np.linalg.cholesky((2.38 ** 2 / d) * (M2 / (n - 1.0) + 1e-9 * np.eye(d)))
        else:
            if ok:
                acc += 1
            k = it - n_burn
            if k % thin == 0 and k // thin < n_keep:
                out[k // thin] = to_theta(x, kind)
                lls[k // thin] = cur_ll
    return out, lls, acc / (n_iter - n_burn), math.exp(log_s)


def neg_log_target(ll, data, kind, pa, pb):
    def f(x):
        v = -log_target(ll, data, np.asarray(x, dtype=np.float64), kind, pa, pb)
        return v if np.isfinite(v) else np.inf
    return f


def optimise(f, x_init, rng, n_starts):
    starts = [x_init] + [x_init + rng.standard_normal(x_init.size) for _ in range(n_starts - 1)]
    bounds = [(-X_BOUND, X_BOUND)] * x_init.size
    opts = []
    with np.errstate(invalid="ignore", over="ignore"):
        for x0 in starts:
            r = minimize(f, x0, method="Nelder-Mead", bounds=bounds,
                         options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
            q = min((minimize(f, y, method="L-BFGS-B", bounds=bounds, options=LBFGS) for y in (x0, r.x)),
                    key=lambda o: o.fun)
            opts.append((q.fun, q.x))
    opts.sort(key=lambda q: q[0])
    return [x for _, x in opts], np.array([-v for v, _ in opts])


def laplace_cov(f, x):
    d = x.size
    H = np.empty((d, d))
    e = 1e-3
    I = np.eye(d) * e
    for i in range(d):
        for j in range(d):
            H[i, j] = (f(x + I[i] + I[j]) - f(x + I[i] - I[j]) - f(x - I[i] + I[j]) + f(x - I[i] - I[j])) / (4 * e * e)
    vals, vecs = np.linalg.eigh(0.5 * (H + H.T))
    return (vecs / np.maximum(np.abs(vals), 1.0)) @ vecs.T


def prepare(ll, data, names, prior, x_init, n_chains, seed):
    kind, pa, pb = prior_arrays(names, prior)
    rng = np.random.default_rng(seed)
    f = neg_log_target(ll, data, kind, pa, pb)
    xs, lps = optimise(f, x_init, rng, n_chains)
    d = x_init.size
    Lc = np.linalg.cholesky(laplace_cov(f, xs[0]) + 1e-12 * np.eye(d))
    starts = [xs[c if lps[c] >= lps[0] - MODE_GAP else 0] + OVERDISPERSE * Lc @ rng.standard_normal(d)
              for c in range(n_chains)]
    seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(n_chains)]
    return starts, (2.38 / math.sqrt(d)) * Lc, seeds


def run_chain(ll, data, names, prior, x0, L0, n_iter, n_burn, thin, seed):
    kind, pa, pb = prior_arrays(names, prior)
    return am_chain(ll, data, kind, pa, pb, x0, L0, n_iter, n_burn, thin, seed)


def summarize(res, names):
    samples = np.stack([r[0] for r in res])
    diag = {nm: diagnostics(samples[:, :, j]) for j, nm in enumerate(names)}
    return {"samples": samples, "loglik": np.stack([r[1] for r in res]), "acc": [float(r[2]) for r in res],
            "diag": diag, "max_rhat": max(v["rhat"] for v in diag.values()),
            "min_ess_bulk": min(v["ess_bulk"] for v in diag.values()),
            "min_ess_tail": min(v["ess_tail"] for v in diag.values())}


def run_block(ll, data, names, prior, x_init, n_chains, n_iter, n_burn, thin, seed):
    starts, L0, seeds = prepare(ll, data, names, prior, x_init, n_chains, seed)
    return summarize([run_chain(ll, data, names, prior, x0, L0, n_iter, n_burn, thin, s)
                      for x0, s in zip(starts, seeds)], names)


def autocov(x):
    n = x.shape[-1]
    m = 1 << (2 * n - 1).bit_length()
    xc = x - x.mean(-1, keepdims=True)
    f = np.fft.rfft(xc, m, axis=-1)
    return np.fft.irfft(f * np.conj(f), m, axis=-1)[..., :n] / n


def ess(chains):
    M, N = chains.shape
    acov = autocov(chains)
    mean_var = acov[:, 0].mean() * N / (N - 1.0)
    var_plus = mean_var * (N - 1.0) / N + (chains.mean(1).var(ddof=1) if M > 1 else 0.0)
    rho = np.zeros(N)
    rho[0] = 1.0
    r_even, r_odd = 1.0, 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[1] = r_odd
    t = 1
    while t < N - 3 and r_even + r_odd > 0:
        r_even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        r_odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if r_even + r_odd >= 0:
            rho[t + 1], rho[t + 2] = r_even, r_odd
        t += 2
    max_t = t - 2
    if r_odd > 0:
        rho[max_t + 1] = r_odd
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = 0.5 * (rho[t - 1] + rho[t])
        t += 2
    tau = -1.0 + 2.0 * rho[:max_t + 1].sum() + rho[max_t + 1]
    return float(M * N / max(tau, 1.0 / math.log10(M * N)))


def split(x):
    h = x.shape[1] // 2
    return np.concatenate([x[:, :h], x[:, -h:]], 0)


def znorm(x):
    r = rankdata(x, method="average").reshape(x.shape)
    return ndtri((r - 0.375) / (x.size + 0.25))


def rhat_basic(x):
    M, N = x.shape
    W = x.var(1, ddof=1).mean()
    B = N * x.mean(1).var(ddof=1)
    return float(np.sqrt(((N - 1.0) / N * W + B / N) / W))


def diagnostics(x):
    xs = split(x)
    z = znorm(xs)
    zf = znorm(np.abs(xs - np.median(xs)))
    q05, q95 = np.quantile(xs, [0.05, 0.95])
    return {"rhat": max(rhat_basic(z), rhat_basic(zf)), "ess_bulk": ess(z),
            "ess_tail": min(ess((xs <= q05).astype(float)), ess((xs <= q95).astype(float)))}


def waic(pw):
    mx = pw.max(0)
    lppd = mx + np.log(np.exp(pw - mx).mean(0))
    p = pw.var(0, ddof=1)
    return {"waic": float(-2.0 * (lppd.sum() - p.sum())), "lppd": float(lppd.sum()), "p_waic": float(p.sum()),
            "pointwise": -2.0 * (lppd - p)}
