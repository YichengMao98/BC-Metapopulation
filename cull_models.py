import math

import numpy as np
import pandas as pd
from numba import njit

LAT = 5
DET = 2
PSI_CAP = 0.999
WINDOW = (20, 130)

ALARM_CODE = {"ex": 2, "pw": 1, "hl": 3}
MEM_CODE = {"ml": 0, "pw": 1, "ex": 2}
FIXED_ETA = tuple(f"ex_{m}_eta{e}" for m in ("pw", "ex") for e in (0, 1))
FMD_MODELS = ("baseline",) + tuple(f"{a}_{m}" for a in ALARM_CODE for m in MEM_CODE) + FIXED_ETA
MAIN_MODELS = ("baseline", "ex_ml", "ex_pw", "ex_ex") + FIXED_ETA
TR_NAMES = ("eps", "a0", "a1", "bt")

PRIOR = {k: ("gamma", 1.0, 1.0) for k in ("eps", "a0", "a1", "bt", "c0", "kappa", "lam", "nu")}
PRIOR["eta"] = ("beta", 1.0, 1.0)
INIT = {"eps": 5e-4, "a0": 0.2, "a1": 0.2, "bt": 2.0, "c0": 0.2, "kappa": 0.05, "nu": 1.0, "lam": 1.0,
        "eta": 0.5}


def spec(model):
    if model == "baseline":
        return 0, 0
    a, m = model.split("_")[:2]
    return ALARM_CODE[a], MEM_CODE[m]


def eta_fixed(model):
    return float(model.split("_eta")[1]) if "_eta" in model else -1.0


def cull_names(model):
    ac, mc = spec(model)
    if ac == 0:
        return ("c0",)
    return ("c0", "kappa") + (("nu",) if ac == 3 else ()) + (("lam",) if mc > 0 else ()) \
        + (("eta",) if eta_fixed(model) < 0 else ())


def d3_from_lam(mc, lam):
    return 3.0 ** (-lam) if mc == 1 else np.exp(-2.0 * lam)


def model_seed(model):
    return 1000 * (FMD_MODELS.index(model) + 1)


def log_dist(D):
    ld = np.log(D)
    np.fill_diagonal(ld, np.inf)
    return ld


def load_panel(data_dir):
    f = pd.read_csv(data_dir / "cumbria_farms.csv")
    par = pd.read_csv(data_dir / "cumbria_parishes.csv")
    n = len(par)
    N = par["n_farms"].to_numpy().astype(np.int64)
    coords = par[["x_km", "y_km"]].to_numpy()
    D = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    ip, cu = f[f["status"] == "IP"], f[f["status"] == "CP_DC"]
    oh = np.zeros((len(ip), n), dtype=np.int64)
    oh[np.arange(len(ip)), ip["parish_index"].to_numpy()] = 1
    oc = np.zeros((len(cu), n), dtype=np.int64)
    oc[np.arange(len(cu)), cu["parish_index"].to_numpy()] = 1
    inf, rep, cull = (ip[k].to_numpy().astype(np.int64)[None] for k in ("infect_day", "report_day", "cull_day"))
    cday = cu["cull_day"].to_numpy().astype(np.int64)[None]
    days = np.arange(WINDOW[0], WINDOW[1] + 1)
    d = days[:, None]
    full = np.arange(WINDOW[1] + 1)[:, None]
    newE = (d == inf).astype(np.int64) @ oh
    return {"N": N, "D": D, "days": days, "newE": newE, "seedE": newE[0].copy(),
            "S": N[None] - (d > inf).astype(np.int64) @ oh - (d >= cday).astype(np.int64) @ oc,
            "I": ((d >= inf + LAT) & (d < cull)).astype(np.int64) @ oh,
            "Q": ((d >= rep) & (d <= cull)).astype(np.int64) @ oh,
            "Kc": (d == cull).astype(np.int64) @ oh,
            "cpdc": (d == cday).astype(np.int64) @ oc,
            "rep_full": (full == rep).astype(np.int64) @ oh}


def trans_data(z):
    N, logd = z["N"], log_dist(z["D"])
    n = N.size
    F = z["I"][1:] / N[None, :]
    Sx = z["S"][1:].astype(np.float64)
    kx = z["newE"][1:]
    M = Sx.T @ F
    np.fill_diagonal(M, 0.0)
    ii, jj = np.nonzero(M)
    idx = np.full((n, n), -1, dtype=np.int64)
    idx[ii, jj] = np.arange(ii.size)
    tt, ci = np.nonzero(kx)
    ptr = np.zeros(tt.size + 1, dtype=np.int64)
    ev_p, ev_f = [], []
    for c in range(tt.size):
        js = np.nonzero(F[tt[c]])[0]
        js = js[js != ci[c]]
        ev_p.append(idx[ci[c], js])
        ev_f.append(F[tt[c], js])
        ptr[c + 1] = ptr[c] + js.size
    return (kx[tt, ci].astype(np.float64), F[tt, ci].copy(), ptr, np.concatenate(ev_p), np.concatenate(ev_f),
            float(Sx.sum()), float((Sx * F).sum()), logd[ii, jj].copy(), M[ii, jj].copy())


def cull_data(model, z):
    ac, mc = spec(model)
    Q, Kc, days, rep_full, N = z["Q"], z["Kc"], z["days"], z["rep_full"], z["N"]
    tt, ii = np.nonzero(Q)
    R = rep_full.sum(1)
    rd = np.nonzero(R)[0]
    ptr = np.zeros(N.size + 1, dtype=np.int64)
    pday, pcnt = [], []
    for i in range(N.size):
        s = np.nonzero(rep_full[:, i])[0]
        pday.append(s)
        pcnt.append(rep_full[s, i])
        ptr[i + 1] = ptr[i] + s.size
    Nf = N.astype(np.float64)
    return (ac, mc, rep_full.shape[0], days[tt].astype(np.int64), ii.astype(np.int64),
            Q[tt, ii].astype(np.float64), Kc[tt, ii].astype(np.float64), rd.astype(np.int64), R[rd].astype(np.float64),
            ptr, np.concatenate(pday).astype(np.int64), np.concatenate(pcnt).astype(np.float64),
            1.0 / Nf, 1.0 / (Nf.sum() - Nf), eta_fixed(model))


@njit(cache=True, fastmath=True, error_model="numpy")
def ll_trans(th, d):
    k, f0, ptr, ev_p, ev_f, sumS, A, pr_ld, pr_m = d
    eps, a0, a1, bt = th[0], th[1], th[2], th[3]
    kern = np.empty(pr_ld.size)
    s = 0.0
    for p in range(pr_ld.size):
        kern[p] = math.exp(-bt * pr_ld[p])
        s += pr_m[p] * kern[p]
    acc = -eps * sumS - a0 * A - a1 * s
    for c in range(k.size):
        e = 0.0
        for q in range(ptr[c], ptr[c + 1]):
            e += ev_f[q] * kern[ev_p[q]]
        h = eps + a0 * f0[c] + a1 * e
        acc += k[c] * (math.log(-math.expm1(-h)) + h)
    return acc


@njit(cache=True, error_model="numpy")
def mem_weights(mc, lam, T):
    w = np.zeros(T)
    if mc == 0:
        w[1] = 1.0
        return w
    for kk in range(1, T):
        w[kk] = kk ** (-lam) if mc == 1 else math.exp(-lam * (kk - 1.0))
    return w


@njit(cache=True, error_model="numpy")
def unpack(th, ac, mc, ef):
    if ac == 0:
        return th[0], 1.0, 0.0, 0.0, 0.0
    p = 2
    a2 = 0.0
    if ac == 3:
        a2 = th[2]
        p = 3
    lam = 0.0
    if mc > 0:
        lam = th[p]
        p += 1
    return th[0], th[1], a2, lam, th[p] if ef < 0 else ef


@njit(cache=True, error_model="numpy")
def alarm_hazard(ac, kappa, a2, psi):
    if ac == 1:
        return -math.log1p(-min(psi, PSI_CAP)) / kappa
    if ac == 2:
        return psi / kappa
    return math.log1p((psi / kappa) ** a2)


@njit(cache=True, error_model="numpy")
def cull_hazard(th, d):
    ac, mc, T, tt, ii, Qc, Kc, rd, rc, ptr, pday, pcnt, invN, invE, ef = d
    m = tt.size
    h = np.empty(m)
    if ac == 0:
        h[:] = th[0]
        return h
    c0, kappa, a2, lam, eta = unpack(th, ac, mc, ef)
    w = mem_weights(mc, lam, T)
    G = np.zeros(T)
    for t in range(T):
        for r in range(rd.size):
            if rd[r] >= t:
                break
            G[t] += w[t - rd[r]] * rc[r]
    for c in range(m):
        t, i = tt[c], ii[c]
        loc = 0.0
        for q in range(ptr[i], ptr[i + 1]):
            if pday[q] >= t:
                break
            loc += w[t - pday[q]] * pcnt[q]
        h[c] = c0 + alarm_hazard(ac, kappa, a2, eta * loc * invN[i] + (1.0 - eta) * (G[t] - loc) * invE[i])
    return h


@njit(cache=True, error_model="numpy")
def ll_cull(th, d):
    h = cull_hazard(th, d)
    Qc, Kc = d[5], d[6]
    acc = 0.0
    for c in range(h.size):
        if Kc[c] > 0:
            acc += Kc[c] * math.log(-math.expm1(-h[c]))
        acc -= (Qc[c] - Kc[c]) * h[c]
    return acc


@njit(cache=True, error_model="numpy")
def pw_cull(th, d):
    h = cull_hazard(th, d)
    Qc, Kc = d[5], d[6]
    out = np.empty(h.size)
    for c in range(h.size):
        out[c] = (math.lgamma(Qc[c] + 1.0) - math.lgamma(Kc[c] + 1.0) - math.lgamma(Qc[c] - Kc[c] + 1.0)
                  + Kc[c] * math.log(-math.expm1(-h[c])) - (Qc[c] - Kc[c]) * h[c])
    return out


@njit(cache=True, error_model="numpy")
def simulate(th_tr, th_cu, ac, mc, ef, N, logd, seedE, cpdc, T, seed):
    np.random.seed(seed)
    n = N.size
    Nf = N.astype(np.float64)
    Ntot = Nf.sum()
    eps, a0, a1, bt = th_tr[0], th_tr[1], th_tr[2], th_tr[3]
    Km = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            Km[i, j] = math.exp(-bt * logd[i, j])
    c0, kappa, a2, lam, eta = unpack(th_cu, ac, mc, ef)
    w = mem_weights(mc, lam, T) if ac > 0 else np.zeros(T)
    newE = np.zeros((T, n), dtype=np.int64)
    newR = np.zeros((T, n), dtype=np.int64)
    Kc = np.zeros((T, n), dtype=np.int64)
    Sa = np.zeros((T, n), dtype=np.int64)
    Ia = np.zeros((T, n), dtype=np.int64)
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
        if ac > 0:
            for i in range(n):
                loc[i] = 0.0
                for s in range(t):
                    loc[i] += w[t - s] * newR[s, i]
                G += loc[i]
        for i in range(n):
            if ac == 0:
                h = c0
            else:
                h = c0 + alarm_hazard(ac, kappa, a2, eta * loc[i] / Nf[i] + (1.0 - eta) * (G - loc[i]) / (Ntot - Nf[i]))
            Qa[t, i] = Qn[i]
            Kc[t, i] = np.random.binomial(Qn[i], -math.expm1(-h))
            Qn[i] -= Kc[t, i]
            u = 0
            for s in range(max(t - LAT - DET + 1, 0), t - LAT + 1):
                u += newE[s, i]
            Ia[t, i] = u + Qn[i]
            frac[i] = Ia[t, i] / Nf[i]
            Sa[t, i] = S[i]
        if t == 0:
            for i in range(n):
                newE[0, i] = seedE[i]
                S[i] -= seedE[i]
            continue
        for i in range(n):
            e = 0.0
            for j in range(n):
                e += Km[i, j] * frac[j]
            newE[t, i] = np.random.binomial(S[i], -math.expm1(-(eps + a0 * frac[i] + a1 * e)))
            S[i] -= newE[t, i]
    return newE, newR, Kc, Sa, Ia, Qa
