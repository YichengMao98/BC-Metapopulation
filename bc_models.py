import math

import numpy as np
from numba import njit

N_CITIES = 20
T_MAX = 60
TOTAL_POP = 4_000_000
BOX = 100.0
POP_SD = 0.6
I0_COUNT = 300
COORD_SEED = 2
POP_SEED = 3
INF_PERIOD = 3
N_REP = 100
PSI_CAP = 0.999

MODELS = ("baseline", "ex_ml", "ex_pw", "ex_ex")
ALARM_MODELS = MODELS[1:]
MEM_CODE = {"ml": 0, "pw": 1, "ex": 2}
TR_NAMES = ("a0", "a1", "bt")
PRIOR = {k: ("gamma", 1.0, 1.0) for k in ("a0", "a1", "bt", "kappa", "lam")}
PRIOR["eta"] = ("beta", 1.0, 1.0)
INIT = {"a0": 0.5, "a1": 0.1, "bt": 1.0, "kappa": 0.5, "lam": 1.0, "eta": 0.5}

TRUE_TR = {"a0": 0.7, "a1": 0.2, "bt": 1.5}
ETAS = (0.2, 0.5, 0.8)
MEMORY = {"long": 0.50, "short": 0.20}
STRENGTH = {"strong": 0.5, "weak": 0.2}
MISSPEC = {"eta": 0.5, "memory": "long", "strength": "strong"}
CALIB_ETA = 0.5
CALIB_REPS = 50
RHAT_MAX = 1.01
ESS_MIN = 400


def converged(meta):
    return meta["max_rhat"] <= RHAT_MAX and min(meta["min_ess_bulk"], meta["min_ess_tail"]) >= ESS_MIN


def spec(model):
    if model == "baseline":
        return 0, 0
    return 2, MEM_CODE[model.split("_")[1]]


def names(model):
    ac, mc = spec(model)
    if ac == 0:
        return TR_NAMES
    return TR_NAMES + (("kappa", "lam", "eta") if mc > 0 else ("kappa", "eta"))


def lam_from_d3(mc, d3):
    return -math.log(d3) / math.log(3.0) if mc == 1 else -math.log(d3) / 2.0


def d3_from_lam(mc, lam):
    return 3.0 ** (-lam) if mc == 1 else np.exp(-2.0 * lam)


def gen_coords():
    return np.random.default_rng(COORD_SEED).uniform(0.0, BOX, size=(N_CITIES, 2))


def gen_pop():
    r = np.random.default_rng(POP_SEED).lognormal(0.0, POP_SD, N_CITIES)
    N = np.floor(r / r.sum() * TOTAL_POP).astype(np.int64)
    N[np.argmax(N)] += TOTAL_POP - N.sum()
    return N


def log_dist(coords):
    d = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    np.fill_diagonal(d, 1.0)
    ld = np.log(d)
    np.fill_diagonal(ld, np.inf)
    return ld


def build_states(Is, N, i0):
    T, n = Is.shape
    S = np.zeros((T, n), dtype=np.int64)
    Iv = np.zeros((T, n), dtype=np.int64)
    S[0] = N
    S[0, i0] -= I0_COUNT
    Iv[0, i0] = I0_COUNT
    for t in range(T - 1):
        S[t + 1] = S[t] - Is[t]
        Iv[t + 1] = Iv[t] + Is[t]
        if t >= INF_PERIOD:
            Iv[t + 1] -= Is[t - INF_PERIOD]
        if t == INF_PERIOD - 1:
            Iv[t + 1, i0] -= I0_COUNT
    return S, Iv


def lik_data(model, Is, N, logd, i0):
    ac, mc = spec(model)
    S, Iv = build_states(Is, N, i0)
    Nf = N.astype(np.float64)
    return (Is.astype(np.float64), S.astype(np.float64), Iv / Nf[None, :], 1.0 / Nf, 1.0 / (Nf.sum() - Nf), logd,
            ac, mc)


@njit(cache=True, error_model="numpy")
def mem_weights(mc, lam, T):
    w = np.zeros(T)
    if mc == 0:
        w[1] = 1.0
        return w
    for k in range(1, T):
        w[k] = k ** (-lam) if mc == 1 else math.exp(-lam * (k - 1.0))
    return w


@njit(cache=True, error_model="numpy")
def hazard(th, d):
    Is, S, F, invN, invE, logd, ac, mc = d
    T, n = Is.shape
    a0, a1, bt = th[0], th[1], th[2]
    Km = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            Km[i, j] = math.exp(-bt * logd[i, j])
    H = np.empty((T, n))
    loc = np.zeros(n)
    w = np.zeros(T)
    kappa, eta = 1.0, 0.0
    if ac > 0:
        kappa = th[3]
        if mc > 0:
            w = mem_weights(mc, th[4], T)
            eta = th[5]
        else:
            w = mem_weights(0, 0.0, T)
            eta = th[4]
    for t in range(T):
        G = 0.0
        if ac > 0:
            for i in range(n):
                v = 0.0
                for s in range(t):
                    v += w[t - s] * Is[s, i]
                loc[i] = v
                G += v
        for i in range(n):
            m = 1.0
            if ac > 0:
                m = math.exp(-(eta * loc[i] * invN[i] + (1.0 - eta) * (G - loc[i]) * invE[i]) / kappa)
            e = 0.0
            for j in range(n):
                e += Km[i, j] * F[t, j]
            H[t, i] = m * (a0 * F[t, i] + a1 * e)
    return H


@njit(cache=True, error_model="numpy")
def loglik(th, d):
    H = hazard(th, d)
    Is, S = d[0], d[1]
    T, n = Is.shape
    ll = 0.0
    for t in range(T):
        for i in range(n):
            if Is[t, i] > 0:
                ll += Is[t, i] * math.log(-math.expm1(-H[t, i]))
            ll -= (S[t, i] - Is[t, i]) * H[t, i]
    return ll


@njit(cache=True, error_model="numpy")
def pw_loglik(th, d):
    H = hazard(th, d)
    Is, S = d[0], d[1]
    T, n = Is.shape
    out = np.zeros(T * n)
    for t in range(T):
        for i in range(n):
            if S[t, i] > 0:
                k, s, h = Is[t, i], S[t, i], H[t, i]
                v = math.lgamma(s + 1.0) - math.lgamma(k + 1.0) - math.lgamma(s - k + 1.0) - (s - k) * h
                if k > 0:
                    v += k * math.log(-math.expm1(-h))
                out[t * n + i] = v
    return out


@njit(cache=True, error_model="numpy")
def simulate(th, ac, mc, N, logd, i0, T, seed):
    np.random.seed(seed)
    a0, a1, bt = th[0], th[1], th[2]
    n = N.size
    Nf = N.astype(np.float64)
    Ntot = Nf.sum()
    Km = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            Km[i, j] = math.exp(-bt * logd[i, j])
    w = np.zeros(T)
    kappa, eta = 1.0, 0.0
    if ac > 0:
        kappa, eta = th[3], th[5]
        w = mem_weights(mc, th[4], T)
    Is = np.zeros((T, n), dtype=np.int64)
    Abar = np.zeros(T)
    S = N.copy()
    S[i0] -= I0_COUNT
    Iv = np.zeros(n, dtype=np.int64)
    Iv[i0] = I0_COUNT
    loc = np.zeros(n)
    for t in range(T):
        G = 0.0
        if ac > 0:
            for i in range(n):
                v = 0.0
                for s in range(t):
                    v += w[t - s] * Is[s, i]
                loc[i] = v
                G += v
        for i in range(n):
            m = 1.0
            if ac > 0:
                m = math.exp(-(eta * loc[i] / Nf[i] + (1.0 - eta) * (G - loc[i]) / (Ntot - Nf[i])) / kappa)
            Abar[t] += (1.0 - m) * Nf[i] / Ntot
            e = 0.0
            for j in range(n):
                e += Km[i, j] * Iv[j] / Nf[j]
            Is[t, i] = np.random.binomial(S[i], -math.expm1(-m * (a0 * Iv[i] / Nf[i] + a1 * e)))
        for i in range(n):
            S[i] -= Is[t, i]
            Iv[i] += Is[t, i]
            if t >= INF_PERIOD:
                Iv[i] -= Is[t - INF_PERIOD, i]
        if t == INF_PERIOD - 1:
            Iv[i0] -= I0_COUNT
    return Is, Abar


def sim_theta(theta):
    return np.array([theta.get(k, v) for k, v in zip(TR_NAMES + ("kappa", "lam", "eta"), (0.0, 0.0, 0.0, 1.0, 0.0, 0.0))])


def peak_alarm(model, kappa, lam, N, logd, i0):
    ac, mc = spec(model)
    th = np.array([TRUE_TR["a0"], TRUE_TR["a1"], TRUE_TR["bt"], kappa, lam, CALIB_ETA])
    return float(np.mean([simulate(th, ac, mc, N, logd, i0, T_MAX, 7919 * (r + 1))[1].max() for r in range(CALIB_REPS)]))


def calibrate_kappa(model, lam, target, N, logd, i0):
    lo, hi = math.log(1e-6), math.log(10.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if peak_alarm(model, math.exp(mid), lam, N, logd, i0) > target:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def memory_levels(model):
    return MEMORY if spec(model)[1] > 0 else {"none": 0.0}


def configs(kappas):
    out = []
    for model in ALARM_MODELS:
        mc = spec(model)[1]
        for mem, d3 in memory_levels(model).items():
            for strength, target in STRENGTH.items():
                for eta in ETAS:
                    theta = {**TRUE_TR, "kappa": kappas[f"{model}_{mem}_{strength}"], "eta": eta}
                    if mc > 0:
                        theta["lam"] = lam_from_d3(mc, d3)
                    misspec = (eta == MISSPEC["eta"] and mem in (MISSPEC["memory"], "none") and strength == MISSPEC["strength"])
                    out.append({"tag": f"{model}_{mem}_{strength}_eta{eta:.1f}", "model": model, "memory": mem,
                                "strength": strength, "d3": d3, "peak_alarm": target, "theta": theta, "misspec": misspec})
    out.append({"tag": "baseline", "model": "baseline", "memory": "none", "strength": "none", "d3": float("nan"),
                "peak_alarm": 0.0, "theta": dict(TRUE_TR), "misspec": True})
    return out


def fit_models(cfg):
    return list(MODELS) if cfg["misspec"] else [cfg["model"]]
