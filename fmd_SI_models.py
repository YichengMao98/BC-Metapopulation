import math

import numpy as np
from numba import njit
from scipy.special import gammaln

from cull_models import (DET, INIT, LAT, PRIOR, TR_NAMES, alarm_hazard, cull_data, cull_hazard, cull_names, log_dist,
                         mem_weights, trans_data, unpack)

TAU = 104
BASE_CULL = "ex_pw"
TRANS_PULSE = "trans_pulse"
CULL_TP = "ex_pw_tp"
TR_PULSE_NAMES = TR_NAMES + ("eps1", "rho")
TP_NAMES = cull_names(BASE_CULL) + ("c1",)
SI_PRIOR = {**PRIOR, "eps1": ("gamma", 1.0, 1.0), "rho": ("gamma", 1.0, 1.0), "c1": ("gamma", 1.0, 1.0)}
SI_INIT = {**INIT, "eps1": 5e-4, "rho": 0.1, "c1": 0.5}


def lag_days(z):
    return (z["days"][1:] - z["days"][0]).astype(np.float64)


def trans_pulse_data(z):
    u = lag_days(z)
    tt, _ = np.nonzero(z["newE"][1:])
    return trans_data(z) + (u[tt].copy(), u, z["S"][1:].sum(1).astype(np.float64))


def cull_tp_data(z):
    return cull_data(BASE_CULL, z), TAU


@njit(cache=True, fastmath=True, error_model="numpy")
def ll_trans_pulse(th, d):
    k, f0, ptr, ev_p, ev_f, sumS, A, pr_ld, pr_m, uev, u, Sday = d
    eps, a0, a1, bt, eps1, rho = th[0], th[1], th[2], th[3], th[4], th[5]
    kern = np.empty(pr_ld.size)
    s = 0.0
    for p in range(pr_ld.size):
        kern[p] = math.exp(-bt * pr_ld[p])
        s += pr_m[p] * kern[p]
    sg = 0.0
    for t in range(u.size):
        sg += Sday[t] * math.exp(-rho * u[t])
    acc = -eps * sumS - eps1 * sg - a0 * A - a1 * s
    for c in range(k.size):
        e = 0.0
        for q in range(ptr[c], ptr[c + 1]):
            e += ev_f[q] * kern[ev_p[q]]
        h = eps + eps1 * math.exp(-rho * uev[c]) + a0 * f0[c] + a1 * e
        acc += k[c] * (math.log(-math.expm1(-h)) + h)
    return acc


@njit(cache=True, error_model="numpy")
def tp_hazard(th, d):
    base, tau = d
    h = cull_hazard(th, base)
    tt = base[3]
    for c in range(h.size):
        if tt[c] >= tau:
            h[c] += th[th.size - 1]
    return h


@njit(cache=True, error_model="numpy")
def ll_cull_tp(th, d):
    h = tp_hazard(th, d)
    Qc, Kc = d[0][5], d[0][6]
    acc = 0.0
    for c in range(h.size):
        if Kc[c] > 0:
            acc += Kc[c] * math.log(-math.expm1(-h[c]))
        acc -= (Qc[c] - Kc[c]) * h[c]
    return acc


@njit(cache=True, error_model="numpy")
def pw_cull_tp(th, d):
    h = tp_hazard(th, d)
    Qc, Kc = d[0][5], d[0][6]
    out = np.empty(h.size)
    for c in range(h.size):
        out[c] = (math.lgamma(Qc[c] + 1.0) - math.lgamma(Kc[c] + 1.0) - math.lgamma(Qc[c] - Kc[c] + 1.0)
                  + Kc[c] * math.log(-math.expm1(-h[c])) - (Qc[c] - Kc[c]) * h[c])
    return out


def waic_trans(samples, z):
    N = z["N"].astype(np.float64)
    S = z["S"][1:].astype(np.float64)
    k = z["newE"][1:].astype(np.float64)
    F = z["I"][1:] / N[None, :]
    u = lag_days(z)[:, None]
    logd = log_dist(z["D"])
    lc = gammaln(S + 1.0) - gammaln(k + 1.0) - gammaln(S - k + 1.0)
    mx = np.full(S.shape, -np.inf)
    se, mu, m2 = np.zeros(S.shape), np.zeros(S.shape), np.zeros(S.shape)
    for d, th in enumerate(samples):
        pulse = th[4] * np.exp(-th[5] * u) if th.size > 4 else 0.0
        H = th[0] + pulse + th[1] * F + th[2] * (F @ np.exp(-th[3] * logd))
        L = lc + k * np.log(-np.expm1(-H)) - (S - k) * H
        up = np.maximum(mx, L)
        se = se * np.exp(mx - up) + np.exp(L - up)
        mx = up
        delta = L - mu
        mu += delta / (d + 1)
        m2 += delta * (L - mu)
    lppd = mx + np.log(se / samples.shape[0])
    p = m2 / (samples.shape[0] - 1)
    return {"waic": float(-2.0 * (lppd.sum() - p.sum())), "lppd": float(lppd.sum()), "p_waic": float(p.sum())}


@njit(cache=True, error_model="numpy")
def simulate_si(th_tr, th_cu, ac, mc, ef, tau, N, logd, seedE, cpdc, day0, T, seed):
    np.random.seed(seed)
    n = N.size
    Nf = N.astype(np.float64)
    Ntot = Nf.sum()
    eps, a0, a1, bt = th_tr[0], th_tr[1], th_tr[2], th_tr[3]
    eps1 = th_tr[4] if th_tr.size > 4 else 0.0
    rho = th_tr[5] if th_tr.size > 4 else 0.0
    Km = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            Km[i, j] = math.exp(-bt * logd[i, j])
    c0, kappa, a2, lam, eta = unpack(th_cu, ac, mc, ef)
    c1 = th_cu[th_cu.size - 1] if tau >= 0 else 0.0
    w = mem_weights(mc, lam, T)
    newE = np.zeros((T, n), dtype=np.int64)
    newR = np.zeros((T, n), dtype=np.int64)
    Kc = np.zeros((T, n), dtype=np.int64)
    Qa = np.zeros((T, n), dtype=np.int64)
    S = N.copy()
    Qn = np.zeros(n, dtype=np.int64)
    loc = np.zeros(n)
    frac = np.zeros(n)
    for t in range(T):
        for i in range(n):
            S[i] -= min(cpdc[t, i], S[i])
        if t - LAT - DET >= 0:
            for i in range(n):
                newR[t, i] = newE[t - LAT - DET, i]
                Qn[i] += newR[t, i]
        G = 0.0
        for i in range(n):
            loc[i] = 0.0
            for s in range(t):
                loc[i] += w[t - s] * newR[s, i]
            G += loc[i]
        step = c1 if 0 <= tau <= t + day0 else 0.0
        for i in range(n):
            h = c0 + alarm_hazard(ac, kappa, a2, eta * loc[i] / Nf[i] + (1.0 - eta) * (G - loc[i]) / (Ntot - Nf[i])) + step
            Qa[t, i] = Qn[i]
            Kc[t, i] = np.random.binomial(Qn[i], -math.expm1(-h))
            Qn[i] -= Kc[t, i]
            u = 0
            for s in range(max(t - LAT - DET + 1, 0), t - LAT + 1):
                u += newE[s, i]
            frac[i] = (u + Qn[i]) / Nf[i]
        if t == 0:
            for i in range(n):
                newE[0, i] = seedE[i]
                S[i] -= seedE[i]
            continue
        for i in range(n):
            e = 0.0
            for j in range(n):
                e += Km[i, j] * frac[j]
            newE[t, i] = np.random.binomial(S[i], -math.expm1(-(eps + eps1 * math.exp(-rho * t) + a0 * frac[i] + a1 * e)))
            S[i] -= newE[t, i]
    return newE, newR, Kc, Qa
