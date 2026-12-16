import os
from pathlib import Path

import numpy as np
import pandas as pd

from cull_models import FMD_MODELS, eta_fixed, load_panel, log_dist, spec
from fmd_02_ppc import BAND, N_DRAWS, SEED, cover95, weekly_delay, wis
from fmd_SI_models import BASE_CULL, CULL_TP, TAU, TRANS_PULSE, simulate_si

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
CELLS = {"M0": ("trans", BASE_CULL), "A": (TRANS_PULSE, BASE_CULL), "B": ("trans", CULL_TP), "AB": (TRANS_PULSE, CULL_TP)}


def flat(path):
    s = np.load(path)["samples"]
    return s.reshape(-1, s.shape[-1])


def main():
    fits = ROOT / "fmd"
    out = fits / "SI"
    z = load_panel(DATA)
    days = z["days"]
    T = days.size
    wk = (days - days[0]) // 7
    nw = wk.max() + 1
    y_e, y_r, y_p = z["newE"].sum(1), z["rep_full"][days[0]:].sum(1), z["newE"]
    n = y_p.shape[1]
    y_d = weekly_delay(z["Kc"], z["Q"], wk)
    ok = np.isfinite(y_d)
    y_d = y_d[ok]
    samples = {"trans": flat(fits / "trans.npz"), BASE_CULL: flat(fits / f"{BASE_CULL}.npz"),
               TRANS_PULSE: flat(out / f"{TRANS_PULSE}.npz"), CULL_TP: flat(out / f"{CULL_TP}.npz")}
    rng = np.random.default_rng(SEED)
    pick = rng.choice(samples["trans"].shape[0], N_DRAWS, replace=False)
    seeds = {m: [int(rng.integers(1, 2**31 - 1)) for _ in range(N_DRAWS)] for m in FMD_MODELS}[BASE_CULL]
    ac, mc = spec(BASE_CULL)
    ef = eta_fixed(BASE_CULL)
    sim_args = (z["N"], log_dist(z["D"]), z["seedE"], z["cpdc"], int(days[0]), T)
    summ, daily, weekly = [], [], []
    for cell, (tb, cb) in CELLS.items():
        tr, cu = samples[tb][pick], samples[cb][pick]
        tau = TAU if cb == CULL_TP else -1
        E, R, D = np.empty((N_DRAWS, T)), np.empty((N_DRAWS, T)), np.empty((N_DRAWS, int(ok.sum())))
        P = np.empty((N_DRAWS, T, n))
        for k in range(N_DRAWS):
            sim = simulate_si(tr[k], cu[k], ac, mc, ef, tau, *sim_args, seeds[k])
            P[k] = sim[0]
            E[k], R[k] = sim[0].sum(1), sim[1].sum(1)
            D[k] = weekly_delay(sim[2], sim[3], wk)[ok]
        tot = E.sum(1)
        dlo, dhi = np.nanquantile(D, [0.025, 0.975], 0)
        summ.append({"model": cell, "trans": tb, "cull": cb, "wis_exposures": wis(y_e, E).mean(),
                     "wis_exposures_patch": wis(y_p, P).mean(), "wis_reports": wis(y_r, R).mean(),
                     "cov95_exposures": cover95(y_e, E), "cov95_reports": cover95(y_r, R),
                     "cov95_weekly_delay": float(((y_d >= dlo) & (y_d <= dhi)).mean()),
                     "obs_total": int(y_e.sum()), "pred_total_med": np.median(tot),
                     "pred_total_q025": np.quantile(tot, 0.025), "pred_total_q975": np.quantile(tot, 0.975)})
        qe, qr, qd = np.quantile(E, BAND, 0), np.quantile(R, BAND, 0), np.nanquantile(D, BAND, 0)
        daily.append(pd.DataFrame({"model": cell, "day": days, "obs_exposures": y_e, "obs_reports": y_r,
                                   **{f"exp_q{int(b * 1000):03d}": qe[j] for j, b in enumerate(BAND)},
                                   **{f"rep_q{int(b * 1000):03d}": qr[j] for j, b in enumerate(BAND)}}))
        weekly.append(pd.DataFrame({"model": cell, "week_start_day": days[0] + 7 * np.arange(nw)[ok], "obs_delay": y_d,
                                    **{f"delay_q{int(b * 1000):03d}": qd[j] for j, b in enumerate(BAND)}}))
        s = summ[-1]
        print(f"  {cell:3s} WIS exp={s['wis_exposures']:.2f} patch={s['wis_exposures_patch']:.4f} "
              f"cov95 exp={s['cov95_exposures']:.2f} delay={s['cov95_weekly_delay']:.2f}  total {s['pred_total_med']:.0f} "
              f"[{s['pred_total_q025']:.0f}, {s['pred_total_q975']:.0f}] (obs {s['obs_total']})", flush=True)
    pp = out / "ppc"
    pp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summ).to_csv(pp / "ppc_summary.csv", index=False)
    pd.concat(daily).to_csv(pp / "ppc_daily.csv", index=False)
    pd.concat(weekly).to_csv(pp / "ppc_weekly_delay.csv", index=False)
    print(f"-> {pp}")


if __name__ == "__main__":
    main()
