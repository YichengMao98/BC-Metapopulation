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
import pandas as pd

from bc_models import MODELS, N_REP, T_MAX, converged, fit_models, sim_theta, simulate, spec

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
N_CPUS = int(os.environ.get("ILM_N_CPUS", os.cpu_count()))
N_DRAWS = int(os.environ.get("SIM_PPC_DRAWS", 500))
ALPHAS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
BAND = np.array([0.025, 0.25, 0.5, 0.75, 0.975])


def stable_seed(*items):
    return int(hashlib.sha256("|".join(map(str, items)).encode()).hexdigest(), 16) % (2**31 - 1)


def wis(y, sims):
    a = ALPHAS.reshape((-1,) + (1,) * y.ndim)
    med = np.median(sims, 0)
    lo = np.quantile(sims, ALPHAS / 2, 0)
    hi = np.quantile(sims, 1 - ALPHAS / 2, 0)
    ints = (hi - lo) + 2 / a * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return float(((0.5 * np.abs(y - med) + (a / 2 * ints).sum(0)) / (ALPHAS.size + 0.5)).mean())


def cover95(y, sims):
    lo, hi = np.quantile(sims, [0.025, 0.975], 0)
    return float(((y >= lo) & (y <= hi)).mean())


def out_dir(tag, model):
    return ROOT / "sim" / tag / "ppc" / model


def ppc_one(args):
    tag, gen, rep, model = args
    out = out_dir(tag, model)
    if (out / f"rep_{rep:03d}.json").exists():
        return 0.0
    t0 = time.perf_counter()
    z = np.load(ROOT / "configs" / "cities.npz")
    N, logd, i0 = z["N"], z["logd"], int(z["i0"])
    obs = np.load(ROOT / "sim" / tag / "datasets.npz")["Is"][rep].astype(np.float64)
    f = np.load(ROOT / "sim" / tag / "fits" / model / f"rep_{rep:03d}.npz")
    pn = [str(x) for x in f["names"]]
    rng = np.random.default_rng(stable_seed(tag, rep, model, "ppc"))
    draws = f["draws"][rng.choice(f["draws"].shape[0], N_DRAWS, replace=False)]
    ac, mc = spec(model)
    sims = np.stack([simulate(sim_theta(dict(zip(pn, d))), ac, mc, N, logd, i0, T_MAX,
                              int(rng.integers(1, 2**31 - 1)))[0] for d in draws]).astype(np.float64)
    tot, y_tot = sims.sum(2), obs.sum(1)
    flat, y_flat = sims.reshape(N_DRAWS, -1), obs.ravel()
    ar = sims.sum((1, 2)) / N.sum()
    meta = {"tag": tag, "gen_model": gen, "fit_model": model, "rep": rep, "n_draws": N_DRAWS,
            "wis_total": wis(y_tot, tot), "wis_patch": wis(y_flat, flat),
            "cov95_total": cover95(y_tot, tot), "cov95_patch": cover95(y_flat, flat),
            "ar_obs": float(obs.sum() / N.sum()), "ar_pred_median": float(np.median(ar)),
            "ar_pred_q025": float(np.quantile(ar, 0.025)), "ar_pred_q975": float(np.quantile(ar, 0.975)),
            "seconds": time.perf_counter() - t0}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"rep_{rep:03d}.npz", q_total=np.quantile(tot, BAND, 0),
                        q_patch=np.quantile(sims, BAND, 0))
    with open(out / f"rep_{rep:03d}.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta["seconds"]


def fit_meta(tag, model, rep):
    return json.load(open(ROOT / "sim" / tag / "fits" / model / f"rep_{rep:03d}.json"))


def summarise(cfgs, n_rep):
    tags = {c["model"]: c["tag"] for c in cfgs}
    df = pd.DataFrame([{**json.load(open(out_dir(tags[g], m) / f"rep_{r:03d}.json")),
                        "converged": converged(fit_meta(tags[g], m, r))}
                       for g in MODELS for r in range(n_rep) for m in MODELS])
    key = pd.MultiIndex.from_frame(df[["gen_model", "rep"]])
    ref = df[df["fit_model"] == df["gen_model"]].set_index(["gen_model", "rep"])
    ref_ok = ref["converged"].reindex(key).to_numpy()
    for s in ("total", "patch"):
        ratio = df[f"wis_{s}"].to_numpy() / ref[f"wis_{s}"].reindex(key).to_numpy()
        df[f"rel_wis_{s}"] = np.where(ref_ok, ratio, np.nan)
    df["ar_abs_err"] = (df["ar_pred_median"] - df["ar_obs"]).abs()
    df["ar_cov95"] = ((df["ar_obs"] >= df["ar_pred_q025"]) & (df["ar_obs"] <= df["ar_pred_q975"])).astype(float)
    cols = ["wis_total", "wis_patch", "rel_wis_total", "rel_wis_patch", "cov95_total", "cov95_patch", "ar_abs_err",
            "ar_cov95"]
    ok = df[df["converged"]]
    sm = ok.groupby(["gen_model", "fit_model"], sort=False)[cols].mean().reset_index()
    sm["n_converged"] = ok.groupby(["gen_model", "fit_model"], sort=False).size().to_numpy()
    out = ROOT / "sim" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "s2_ppc_detail.csv", index=False)
    sm.to_csv(out / "s2_ppc_summary.csv", index=False)

    z = np.load(ROOT / "configs" / "cities.npz")
    n = z["N"].size
    obs = np.stack([np.load(ROOT / "sim" / tags[g] / "datasets.npz")["Is"][:n_rep].astype(np.float64) for g in MODELS])
    q_total = np.full((len(MODELS), len(MODELS), BAND.size, T_MAX), np.nan)
    q_patch = np.full((len(MODELS), len(MODELS), BAND.size, T_MAX, n), np.nan)
    n_conv = np.zeros((len(MODELS), len(MODELS)), dtype=np.int64)
    for gi, g in enumerate(MODELS):
        for fi, m in enumerate(MODELS):
            reps = df.loc[(df["gen_model"] == g) & (df["fit_model"] == m) & df["converged"], "rep"].to_numpy()
            n_conv[gi, fi] = reps.size
            if reps.size:
                q = [np.load(out_dir(tags[g], m) / f"rep_{r:03d}.npz") for r in reps]
                q_total[gi, fi] = np.mean([x["q_total"] for x in q], 0)
                q_patch[gi, fi] = np.mean([x["q_patch"] for x in q], 0)
    np.savez_compressed(out / "s2_ppc_bands.npz", models=np.array(MODELS), band=BAND, q_total=q_total, q_patch=q_patch,
                        n_converged=n_conv, obs_total=obs.sum(3).mean(1), obs_patch=obs.mean(1),
                        obs_total_reps=obs.sum(3))

    pd.set_option("display.width", 200)
    for c in cols:
        print(f"\n{c} (rows generating model, columns fitted model)")
        print(sm.pivot(index="gen_model", columns="fit_model", values=c).reindex(index=MODELS, columns=MODELS)
              .round(3).to_string())
    print(f"\n-> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--n_rep", type=int, default=N_REP)
    a = p.parse_args()
    cfgs = [c for c in json.load(open(ROOT / "configs" / "sim_configs.json"))["configs"] if c["misspec"]]
    tasks = [(c["tag"], c["model"], r, m) for c in cfgs for r in range(a.n_rep) for m in fit_models(c)]
    mine = tasks[a.shard::a.shards]
    print(f"shard {a.shard}/{a.shards}  tasks={len(mine)}  draws={N_DRAWS}  procs={N_CPUS}", flush=True)
    w0 = time.perf_counter()
    with Pool(processes=N_CPUS) as pool:
        for k, sec in enumerate(pool.imap_unordered(ppc_one, mine), 1):
            if k % 100 == 0 or k == len(mine):
                print(f"    {k}/{len(mine)}  {sec:.1f}s  wall {time.perf_counter() - w0:.0f}s", flush=True)
    done = sum((out_dir(t, m) / f"rep_{r:03d}.json").exists() for t, _, r, m in tasks)
    if done < len(tasks):
        print(f"{done}/{len(tasks)} fits done, summary waits for the remaining shards")
        return
    summarise(cfgs, a.n_rep)


if __name__ == "__main__":
    main()
