import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bc_models import INIT, N_REP, PRIOR, fit_models, lik_data, loglik, names, pw_loglik
from mcmc_core import run_block, waic, x_from_theta

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
N_CPUS = int(os.environ.get("ILM_N_CPUS", os.cpu_count()))
N_CHAINS = int(os.environ.get("SIM_CHAINS", 4))
N_ITER = int(os.environ.get("SIM_ITER", 50000))
N_BURN = int(os.environ.get("SIM_BURN", 10000))
THIN = int(os.environ.get("SIM_THIN", 10))
N_SAVE = 1000


def stable_seed(*items):
    return int(hashlib.sha256("|".join(map(str, items)).encode()).hexdigest(), 16) % (2**31 - 1)


def fit_one(args):
    tag, rep, model = args
    out = ROOT / "sim" / tag / "fits" / model
    if (out / f"rep_{rep:03d}.json").exists():
        return tag, rep, model, 0.0
    t0 = time.perf_counter()
    z = np.load(ROOT / "configs" / "cities.npz")
    Is = np.load(ROOT / "sim" / tag / "datasets.npz")["Is"][rep]
    d = lik_data(model, Is, z["N"], z["logd"], int(z["i0"]))
    pn = names(model)
    r = run_block(loglik, d, pn, PRIOR, x_from_theta(pn, PRIOR, [INIT[k] for k in pn]),
                  N_CHAINS, N_ITER, N_BURN, THIN, stable_seed(tag, rep, model))
    flat = r["samples"].reshape(-1, len(pn))
    draws = flat[np.linspace(0, flat.shape[0] - 1, N_SAVE).round().astype(int)]
    w = waic(np.stack([pw_loglik(th, d) for th in draws]))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"rep_{rep:03d}.npz", draws=draws, names=np.array(pn))
    meta = {"tag": tag, "rep": rep, "model": model, "seconds": time.perf_counter() - t0, "acc": r["acc"],
            "max_rhat": r["max_rhat"], "min_ess_bulk": r["min_ess_bulk"], "min_ess_tail": r["min_ess_tail"],
            "diag": r["diag"], "waic": w["waic"], "lppd": w["lppd"], "p_waic": w["p_waic"],
            "n_chains": N_CHAINS, "n_iter": N_ITER, "n_burn": N_BURN, "thin": THIN}
    with open(out / f"rep_{rep:03d}.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    return tag, rep, model, meta["seconds"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--n_rep", type=int, default=N_REP)
    a = p.parse_args()
    cfgs = json.load(open(ROOT / "configs" / "sim_configs.json"))["configs"]
    tasks = [(c["tag"], r, m) for c in cfgs for r in range(a.n_rep) for m in fit_models(c)][a.shard::a.shards]
    print(f"shard {a.shard}/{a.shards}  tasks={len(tasks)}  chains={N_CHAINS} iter={N_ITER} burn={N_BURN} thin={THIN} "
          f"procs={N_CPUS}", flush=True)
    w0 = time.perf_counter()
    with Pool(processes=N_CPUS) as pool:
        for k, (tag, rep, model, sec) in enumerate(pool.imap_unordered(fit_one, tasks), 1):
            if k % 50 == 0 or k == len(tasks):
                print(f"    {k}/{len(tasks)}  {tag} rep {rep} {model} {sec:.0f}s  wall {time.perf_counter() - w0:.0f}s",
                      flush=True)


if __name__ == "__main__":
    main()
