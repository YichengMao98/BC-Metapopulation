import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cull_models import TR_NAMES, cull_data, d3_from_lam, load_panel, pw_cull
from fmd_SI_models import (BASE_CULL, CULL_TP, SI_INIT, SI_PRIOR, TP_NAMES, TR_PULSE_NAMES, TRANS_PULSE,
                           cull_tp_data, ll_cull_tp, ll_trans_pulse, pw_cull_tp, trans_pulse_data, waic_trans)
from mcmc_core import prepare, run_chain, summarize, waic, x_from_theta

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
N_CPUS = int(os.environ.get("ILM_N_CPUS", os.cpu_count()))
N_CHAINS = int(os.environ.get("FMD_CHAINS", 4))
N_ITER = int(os.environ.get("FMD_ITER", 100000))
N_BURN = int(os.environ.get("FMD_BURN", 20000))
THIN = int(os.environ.get("FMD_THIN", 20))
SEED = 52001
BLOCKS = (TRANS_PULSE, CULL_TP)
NAMES = {"trans": TR_NAMES, TRANS_PULSE: TR_PULSE_NAMES, BASE_CULL: TP_NAMES[:-1], CULL_TP: TP_NAMES}
PART = {"trans": "transmission", TRANS_PULSE: "transmission", BASE_CULL: "culling", CULL_TP: "culling"}


def block_inputs(block):
    z = load_panel(DATA)
    if block == TRANS_PULSE:
        return ll_trans_pulse, trans_pulse_data(z), SEED
    return ll_cull_tp, cull_tp_data(z), SEED + 1000


def prep_task(block):
    ll, data, seed = block_inputs(block)
    names = NAMES[block]
    return prepare(ll, data, names, SI_PRIOR, x_from_theta(names, SI_PRIOR, [SI_INIT[n] for n in names]), N_CHAINS,
                   seed)


def chain_task(args):
    block, x0, L0, seed = args
    ll, data, _ = block_inputs(block)
    t0 = time.perf_counter()
    r = run_chain(ll, data, NAMES[block], SI_PRIOR, x0, L0, N_ITER, N_BURN, THIN, seed)
    return r, time.perf_counter() - t0


def waic_task(args):
    block, samples = args
    z = load_panel(DATA)
    flat = samples.reshape(-1, samples.shape[-1])
    if PART[block] == "transmission":
        return waic_trans(flat, z)
    if block == BASE_CULL:
        cd = cull_data(BASE_CULL, z)
        return waic(np.stack([pw_cull(th, cd) for th in flat]))
    cd = cull_tp_data(z)
    return waic(np.stack([pw_cull_tp(th, cd) for th in flat]))


def main():
    fits = ROOT / "fmd"
    out = fits / "SI"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Cumbria SI fit  chains={N_CHAINS} iter={N_ITER} burn={N_BURN} thin={THIN}", flush=True)
    w0 = time.perf_counter()
    with Pool(processes=N_CPUS) as pool:
        preps = dict(zip(BLOCKS, pool.map(prep_task, BLOCKS, chunksize=1)))
        tasks = [(b, x0, preps[b][1], s) for b in BLOCKS for x0, s in zip(preps[b][0], preps[b][2])]
        chains = {b: [] for b in BLOCKS}
        secs = {b: 0.0 for b in BLOCKS}
        for (b, *_), (r, t) in zip(tasks, pool.map(chain_task, tasks, chunksize=1)):
            chains[b].append(r)
            secs[b] += t
        fitted = {b: summarize(chains[b], NAMES[b]) for b in BLOCKS}
        samples = {"trans": np.load(fits / "trans.npz")["samples"], BASE_CULL: np.load(fits / f"{BASE_CULL}.npz")["samples"],
                   **{b: fitted[b]["samples"] for b in BLOCKS}}
        order = ["trans", TRANS_PULSE, BASE_CULL, CULL_TP]
        waics = dict(zip(order, pool.map(waic_task, [(b, samples[b]) for b in order], chunksize=1)))
    print(f"wall {time.perf_counter() - w0:.0f}s  ({len(tasks)} chains on {N_CPUS} processes)", flush=True)
    rows, summary = [], {}
    for block in BLOCKS:
        r = fitted[block]
        names = NAMES[block]
        np.savez_compressed(out / f"{block}.npz", samples=r["samples"], loglik=r["loglik"], names=np.array(names))
        flat = r["samples"].reshape(-1, len(names))
        for j, nm in enumerate(names):
            q = np.quantile(flat[:, j], [0.025, 0.5, 0.975])
            rows.append({"block": block, "param": nm, "median": q[1], "q025": q[0], "q975": q[2], **r["diag"][nm]})
            if nm == "lam":
                q = np.quantile(d3_from_lam(1, flat[:, j]), [0.025, 0.5, 0.975])
                rows.append({"block": block, "param": "d3", "median": q[1], "q025": q[0], "q975": q[2], **r["diag"][nm]})
        summary[block] = {"chain_seconds": secs[block], "acc": r["acc"], "max_rhat": r["max_rhat"],
                          "min_ess_bulk": r["min_ess_bulk"], "min_ess_tail": r["min_ess_tail"]}
    wt = pd.DataFrame([{"part": PART[b], "model": b, "n_params": len(NAMES[b]), "waic": waics[b]["waic"],
                        "lppd": waics[b]["lppd"], "p_waic": waics[b]["p_waic"]} for b in order])
    wt["dwaic"] = wt["waic"] - wt.groupby("part")["waic"].transform("first")
    pt = pd.DataFrame(rows)
    pt.to_csv(out / "params.csv", index=False)
    wt.to_csv(out / "waic.csv", index=False)
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    pd.set_option("display.width", 200)
    print(pt.round(5).to_string(index=False))
    print("\n" + wt.round(1).to_string(index=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
