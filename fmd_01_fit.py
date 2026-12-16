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

from cull_models import (FMD_MODELS, INIT, MAIN_MODELS, PRIOR, TR_NAMES, cull_data, cull_names, d3_from_lam, eta_fixed,
                         ll_cull, ll_trans, load_panel, model_seed, pw_cull, spec, trans_data)
from mcmc_core import prepare, run_chain, summarize, waic, x_from_theta

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
N_CPUS = int(os.environ.get("ILM_N_CPUS", os.cpu_count()))
N_CHAINS = int(os.environ.get("FMD_CHAINS", 4))
N_ITER = int(os.environ.get("FMD_ITER", 100000))
N_BURN = int(os.environ.get("FMD_BURN", 20000))
THIN = int(os.environ.get("FMD_THIN", 20))
SEED = 2001
BLOCKS = ("trans",) + FMD_MODELS


def names_of(block):
    return TR_NAMES if block == "trans" else cull_names(block)


def block_inputs(block):
    z = load_panel(DATA)
    if block == "trans":
        return TR_NAMES, ll_trans, trans_data(z), SEED
    return cull_names(block), ll_cull, cull_data(block, z), SEED + model_seed(block)


def prep_task(block):
    names, ll, data, seed = block_inputs(block)
    return prepare(ll, data, names, PRIOR, x_from_theta(names, PRIOR, [INIT[n] for n in names]), N_CHAINS, seed)


def chain_task(args):
    block, x0, L0, seed = args
    names, ll, data, _ = block_inputs(block)
    t0 = time.perf_counter()
    r = run_chain(ll, data, names, PRIOR, x0, L0, N_ITER, N_BURN, THIN, seed)
    return r, time.perf_counter() - t0


def waic_task(args):
    block, samples = args
    cd = cull_data(block, load_panel(DATA))
    return waic(np.stack([pw_cull(th, cd) for th in samples.reshape(-1, samples.shape[-1])]))


def main():
    out = ROOT / "fmd"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Cumbria fit  chains={N_CHAINS} iter={N_ITER} burn={N_BURN} thin={THIN}", flush=True)
    w0 = time.perf_counter()
    with Pool(processes=N_CPUS) as pool:
        preps = dict(zip(BLOCKS, pool.map(prep_task, BLOCKS, chunksize=1)))
        tasks = [(b, x0, preps[b][1], s) for b in BLOCKS for x0, s in zip(preps[b][0], preps[b][2])]
        chains = {b: [] for b in BLOCKS}
        secs = {b: 0.0 for b in BLOCKS}
        for (b, *_), (r, t) in zip(tasks, pool.map(chain_task, tasks, chunksize=1)):
            chains[b].append(r)
            secs[b] += t
        fits = {b: summarize(chains[b], names_of(b)) for b in BLOCKS}
        waics = dict(zip(FMD_MODELS, pool.map(waic_task, [(b, fits[b]["samples"]) for b in FMD_MODELS], chunksize=1)))
    print(f"wall {time.perf_counter() - w0:.0f}s  ({len(tasks)} chains on {N_CPUS} processes)", flush=True)
    rows, wrows, summary = [], [], {}
    for block in BLOCKS:
        r, w = fits[block], waics.get(block)
        names = names_of(block)
        np.savez_compressed(out / f"{block}.npz", samples=r["samples"], loglik=r["loglik"], names=np.array(names))
        flat = r["samples"].reshape(-1, len(names))
        for j, nm in enumerate(names):
            q = np.quantile(flat[:, j], [0.025, 0.5, 0.975])
            rows.append({"block": block, "param": nm, "median": q[1], "q025": q[0], "q975": q[2], **r["diag"][nm]})
            if nm == "lam":
                q = np.quantile(d3_from_lam(spec(block)[1], flat[:, j]), [0.025, 0.5, 0.975])
                rows.append({"block": block, "param": "d3", "median": q[1], "q025": q[0], "q975": q[2], **r["diag"][nm]})
        summary[block] = {"chain_seconds": secs[block], "acc": r["acc"], "max_rhat": r["max_rhat"],
                          "min_ess_bulk": r["min_ess_bulk"], "min_ess_tail": r["min_ess_tail"]}
        if w is not None:
            a, m = ("none", "none") if block == "baseline" else block.split("_")[:2]
            wrows.append({"model": block, "alarm": a, "memory": m, "eta_fixed": eta_fixed(block),
                          "main": block in MAIN_MODELS,
                          "n_params": len(names), "waic": w["waic"], "lppd": w["lppd"], "p_waic": w["p_waic"]})
    wt = pd.DataFrame(wrows).sort_values("waic")
    wt["dwaic"] = wt["waic"] - wt["waic"].min()
    wt["dwaic_main"] = wt["waic"] - wt.loc[wt["main"], "waic"].min()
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
