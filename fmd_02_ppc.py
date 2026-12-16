import os
from pathlib import Path

import numpy as np
import pandas as pd

from cull_models import FMD_MODELS, eta_fixed, load_panel, log_dist, simulate, spec

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
N_DRAWS = int(os.environ.get("FMD_PPC_DRAWS", 500))
ALPHAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
BAND = [0.025, 0.25, 0.5, 0.75, 0.975]
SEED = 2001


def wis(y, sims):
    a = ALPHAS.reshape((-1,) + (1,) * y.ndim)
    med = np.median(sims, 0)
    lo = np.quantile(sims, ALPHAS / 2, 0)
    hi = np.quantile(sims, 1 - ALPHAS / 2, 0)
    ints = (hi - lo) + 2 / a * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return (0.5 * np.abs(y - med) + (a / 2 * ints).sum(0)) / (ALPHAS.size + 0.5)


def cover95(y, sims):
    lo, hi = np.quantile(sims, [0.025, 0.975], 0)
    return float(((y >= lo) & (y <= hi)).mean())


def weekly_delay(Kc, Q, wk):
    k = np.bincount(wk, Kc.sum(-1), wk.max() + 1)
    q = np.bincount(wk, Q.sum(-1), wk.max() + 1)
    return np.where(k > 0, (q - k) / np.maximum(k, 1), np.nan)


def main():
    z = load_panel(DATA)
    fits = ROOT / "fmd"
    days = z["days"]
    T = days.size
    wk = (days - days[0]) // 7
    nw = wk.max() + 1
    y_e, y_r = z["newE"].sum(1), z["rep_full"][days[0]:].sum(1)
    y_p = z["newE"]
    n = y_p.shape[1]
    y_d = weekly_delay(z["Kc"], z["Q"], wk)
    ok = np.isfinite(y_d)
    y_d = y_d[ok]
    sim_args = (z["N"], log_dist(z["D"]), z["seedE"], z["cpdc"], T)
    rng = np.random.default_rng(SEED)
    tr = np.load(fits / "trans.npz")["samples"].reshape(-1, 4)
    pick = rng.choice(tr.shape[0], N_DRAWS, replace=False)
    summ, daily, weekly = [], [], []
    for model in FMD_MODELS:
        ac, mc = spec(model)
        cu = np.load(fits / f"{model}.npz")["samples"]
        cu = cu.reshape(-1, cu.shape[-1])
        E, R, D = np.empty((N_DRAWS, T)), np.empty((N_DRAWS, T)), np.empty((N_DRAWS, int(ok.sum())))
        P = np.empty((N_DRAWS, T, n))
        for k, d in enumerate(pick):
            out = simulate(tr[d], cu[d], ac, mc, eta_fixed(model), *sim_args, int(rng.integers(1, 2**31 - 1)))
            P[k] = out[0]
            E[k], R[k] = out[0].sum(1), out[1].sum(1)
            D[k] = weekly_delay(out[2], out[5], wk)[ok]
        tot = E.sum(1)
        dlo, dhi = np.nanquantile(D, [0.025, 0.975], 0)
        summ.append({"model": model, "wis_exposures": wis(y_e, E).mean(), "wis_exposures_patch": wis(y_p, P).mean(),
                     "wis_reports": wis(y_r, R).mean(),
                     "cov95_exposures": cover95(y_e, E), "cov95_reports": cover95(y_r, R),
                     "cov95_weekly_delay": float(((y_d >= dlo) & (y_d <= dhi)).mean()),
                     "obs_total": int(y_e.sum()), "pred_total_med": np.median(tot),
                     "pred_total_q025": np.quantile(tot, 0.025), "pred_total_q975": np.quantile(tot, 0.975)})
        qe, qr, qd = np.quantile(E, BAND, 0), np.quantile(R, BAND, 0), np.nanquantile(D, BAND, 0)
        daily.append(pd.DataFrame({"model": model, "day": days, "obs_exposures": y_e, "obs_reports": y_r,
                                   **{f"exp_q{int(b * 1000):03d}": qe[j] for j, b in enumerate(BAND)},
                                   **{f"rep_q{int(b * 1000):03d}": qr[j] for j, b in enumerate(BAND)}}))
        weekly.append(pd.DataFrame({"model": model, "week_start_day": days[0] + 7 * np.arange(nw)[ok], "obs_delay": y_d,
                                    **{f"delay_q{int(b * 1000):03d}": qd[j] for j, b in enumerate(BAND)}}))
        s = summ[-1]
        print(f"  {model:8s} WIS exp={s['wis_exposures']:.2f} patch={s['wis_exposures_patch']:.4f} "
              f"cov95 exp={s['cov95_exposures']:.2f} "
              f"delay={s['cov95_weekly_delay']:.2f}  total {s['pred_total_med']:.0f} "
              f"[{s['pred_total_q025']:.0f}, {s['pred_total_q975']:.0f}] (obs {s['obs_total']})", flush=True)
    out = fits / "ppc"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summ).to_csv(out / "ppc_summary.csv", index=False)
    pd.concat(daily).to_csv(out / "ppc_daily.csv", index=False)
    pd.concat(weekly).to_csv(out / "ppc_weekly_delay.csv", index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
