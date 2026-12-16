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

import bc_models as B
from mcmc_core import run_block, x_from_theta

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
OUT = ROOT / "si_add"
MAIN_SIM = ROOT / "sim"

N_CPUS = int(os.environ.get("ILM_N_CPUS", os.cpu_count()))
N_CHAINS = int(os.environ.get("SIM_CHAINS", 4))
N_ITER = int(os.environ.get("SIM_ITER", 50000))
N_BURN = int(os.environ.get("SIM_BURN", 10000))
THIN = int(os.environ.get("SIM_THIN", 10))
N_SAVE = 1000
N_REP = B.N_REP
LEVELS = (0.5, 0.9, 0.95)
ARRIVAL_FRAC = 0.01  



MAIN_KAPPAS = {
    "ex_ml_none_strong": 0.0053595612774966425, "ex_ml_none_weak": 0.1762443293181333,
    "ex_pw_long_strong": 0.09870058157381897, "ex_pw_long_weak": 0.923965989283471,
    "ex_pw_short_strong": 0.014925189175179694, "ex_pw_short_weak": 0.3697012770987489,
    "ex_ex_long_strong": 0.02188023652645413, "ex_ex_long_weak": 0.5899882173391697,
    "ex_ex_short_strong": 0.009665607168982786, "ex_ex_short_weak": 0.32096676752509146,
}
LAYOUT_COORD_SEED0 = 10000
LAYOUT_POP_SEED0 = 20000


B_CELLS = [(1.25, 0.7, 0.1), (1.25, 0.5, 1.0), (1.25, 0.2, 2.5),
           (1.5, 0.7, 0.2), (1.5, 0.5, 2.0), (1.5, 0.2, 5.0),
           (1.75, 0.7, 0.4), (1.75, 0.5, 4.0), (1.75, 0.2, 12.0)]
B_MODEL = "ex_pw"
B_D3 = 0.5
B_ETA = 0.5
B_KAPPA = MAIN_KAPPAS["ex_pw_long_strong"]
B_MAIN_CELL = (1.5, 0.7, 0.2)
B_MAIN_TAG = "ex_pw_long_strong_eta0.5"  


def stable_seed(*items):
    return int(hashlib.sha256("|".join(map(str, items)).encode()).hexdigest(), 16) % (2**31 - 1)


def configs_A():
    return [c for c in B.configs(MAIN_KAPPAS) if c["model"] != "baseline"]


def b_tag(cell):
    bt, a0, a1 = cell
    return f"B_bt{bt:g}_a0_{a0:g}_a1_{a1:g}"


def configs_B():
    lam = B.lam_from_d3(B.MEM_CODE["pw"], B_D3)
    out = []
    for cell in B_CELLS:
        bt, a0, a1 = cell
        main = cell == B_MAIN_CELL
        out.append({"tag": B_MAIN_TAG if main else b_tag(cell), "cell": b_tag(cell), "model": B_MODEL,
                    "memory": "long", "strength": "strong", "d3": B_D3, "main_cell": main,
                    "theta": {"a0": a0, "a1": a1, "bt": bt, "kappa": B_KAPPA, "lam": lam, "eta": B_ETA}})
    return out



def gen_layout(r):
    coords = np.random.default_rng(LAYOUT_COORD_SEED0 + r).uniform(0.0, B.BOX, size=(B.N_CITIES, 2))
    x = np.random.default_rng(LAYOUT_POP_SEED0 + r).lognormal(0.0, B.POP_SD, B.N_CITIES)
    N = np.floor(x / x.sum() * B.TOTAL_POP).astype(np.int64)
    N[np.argmax(N)] += B.TOTAL_POP - N.sum()  
    return coords, N, int(np.argmax(N)), B.log_dist(coords)


def main_layout():
    coords = B.gen_coords()
    N = B.gen_pop()
    return coords, N, int(np.argmax(N)), B.log_dist(coords)


def load_layouts():
    z = np.load(OUT / "A" / "layouts.npz")
    return z["coords"], z["N"], z["i0"], z["logd"]



def dataset_features(Is, N, logd, i0, th):
    

    T, n = Is.shape
    S, Iv = B.build_states(Is, N, i0)
    F = Iv / N[None, :].astype(float)
    K = np.exp(-th["bt"] * logd)
    np.fill_diagonal(K, 0.0)
    hw = th["a0"] * F
    hb = th["a1"] * F @ K.T
    tot = hw + hb
    with np.errstate(invalid="ignore", divide="ignore"):
        frac_b = np.where(tot > 0, hb / tot, 0.0)
    between = float((Is * frac_b).sum() / max(Is.sum(), 1))
    cum = np.cumsum(Is, 0) / N[None, :]
    reached = cum[-1] >= ARRIVAL_FRAC
    arr = np.array([np.argmax(cum[:, i] >= ARRIVAL_FRAC) for i in range(n)])[reached]
    d = np.exp(logd[i0])
    d = np.delete(d, i0)
    return {"attack_rate": float(Is.sum() / N.sum()), "peak_day": int(Is.sum(1).argmax()),
            "between_share": between, "arrival_sd": float(arr.std()) if arr.size > 1 else np.nan,
            "n_reached": int(reached.sum()), "seed_dist_median": float(np.median(d)),
            "n_max": int(N.max()), "n_min": int(N.min())}



def make_A():
    out = OUT / "A"
    out.mkdir(parents=True, exist_ok=True)
    lay = [gen_layout(r) for r in range(N_REP)]
    np.savez(out / "layouts.npz", coords=np.stack([l[0] for l in lay]), N=np.stack([l[1] for l in lay]),
             i0=np.array([l[2] for l in lay]), logd=np.stack([l[3] for l in lay]))
    print(f"A: {N_REP} layouts  N max {min(l[1].max() for l in lay)} to {max(l[1].max() for l in lay)}  "
          f"N min {min(l[1].min() for l in lay)} to {max(l[1].min() for l in lay)}", flush=True)
    for c in configs_A():
        ac, mc = B.spec(c["model"])
        th = B.sim_theta(c["theta"])
        Is, peak = [], []
        for r, (_, N, i0, logd) in enumerate(lay):
            x, ab = B.simulate(th, ac, mc, N, logd, i0, B.T_MAX, stable_seed("A", c["tag"], r))
            Is.append(x)
            peak.append(ab.max())
        Is = np.stack(Is).astype(np.int64)
        d = out / c["tag"]
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "datasets.npz", Is=Is, peak_alarm=np.array(peak))
        ar = Is.sum((1, 2)) / B.TOTAL_POP
        print(f"  {c['tag']:28s} AR {ar.mean():.3f} ({np.quantile(ar, .025):.3f}, {np.quantile(ar, .975):.3f})  "
              f"A* {np.mean(peak):.3f} ({np.quantile(peak, .025):.3f}, {np.quantile(peak, .975):.3f})", flush=True)


def make_B():
    out = OUT / "B"
    out.mkdir(parents=True, exist_ok=True)
    _, N, i0, logd = main_layout()
    ac, mc = B.spec(B_MODEL)
    for c in configs_B():
        if c["main_cell"]:
            f = MAIN_SIM / B_MAIN_TAG / "datasets.npz"
            print(f"  {c['cell']:28s} main cell, read from {f}" + ("" if f.exists() else "  (NOT FOUND)"), flush=True)
            continue
        th = B.sim_theta(c["theta"])
        sims = [B.simulate(th, ac, mc, N, logd, i0, B.T_MAX, stable_seed("B", c["tag"], r)) for r in range(N_REP)]
        Is = np.stack([s[0] for s in sims]).astype(np.int64)
        peak = np.array([s[1].max() for s in sims])
        d = out / c["tag"]
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "datasets.npz", Is=Is, peak_alarm=peak)
        ar = Is.sum((1, 2)) / B.TOTAL_POP
        print(f"  {c['cell']:28s} AR {ar.mean():.3f} ({np.quantile(ar, .025):.3f}, {np.quantile(ar, .975):.3f})  "
              f"A* {peak.mean():.3f} ({np.quantile(peak, .025):.3f}, {np.quantile(peak, .975):.3f})", flush=True)



def dataset_path(exp, c):
    if exp == "B" and c["main_cell"]:
        return MAIN_SIM / B_MAIN_TAG
    return OUT / exp / c["tag"]


def fit_dir(exp, c):
    return dataset_path(exp, c) / "fits" / c["model"]


def fit_one(args):
    exp, tag, model, rep = args
    out = OUT / exp / tag / "fits" / model
    if (out / f"rep_{rep:03d}.json").exists():
        return exp, tag, rep, 0.0
    t0 = time.perf_counter()
    Is = np.load(OUT / exp / tag / "datasets.npz")["Is"][rep]
    if exp == "A":
        _, Nall, i0all, logdall = load_layouts()
        N, i0, logd = Nall[rep], int(i0all[rep]), logdall[rep]
    else:
        _, N, i0, logd = main_layout()
    d = B.lik_data(model, Is, N, logd, i0)
    pn = B.names(model)
    r = run_block(B.loglik, d, pn, B.PRIOR, x_from_theta(pn, B.PRIOR, [B.INIT[k] for k in pn]),
                  N_CHAINS, N_ITER, N_BURN, THIN, stable_seed(exp, tag, rep, model))
    flat = r["samples"].reshape(-1, len(pn))
    draws = flat[np.linspace(0, flat.shape[0] - 1, N_SAVE).round().astype(int)]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"rep_{rep:03d}.npz", draws=draws, names=np.array(pn))
    meta = {"exp": exp, "tag": tag, "rep": rep, "model": model, "seconds": time.perf_counter() - t0, "acc": r["acc"],
            "max_rhat": r["max_rhat"], "min_ess_bulk": r["min_ess_bulk"], "min_ess_tail": r["min_ess_tail"],
            "diag": r["diag"], "n_chains": N_CHAINS, "n_iter": N_ITER, "n_burn": N_BURN, "thin": THIN}
    with open(out / f"rep_{rep:03d}.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    return exp, tag, rep, meta["seconds"]


def exp_configs(exp):
    return configs_A() if exp == "A" else configs_B()


def fit(exps, shard, shards, n_rep):
    tasks = [(e, c["tag"], c["model"], r) for e in exps for c in exp_configs(e)
             if not (e == "B" and c["main_cell"]) for r in range(n_rep)][shard::shards]
    print(f"shard {shard}/{shards}  tasks={len(tasks)}  chains={N_CHAINS} iter={N_ITER} burn={N_BURN} thin={THIN} "
          f"procs={N_CPUS}", flush=True)
    w0 = time.perf_counter()
    with Pool(processes=N_CPUS) as pool:
        for k, (e, tag, rep, sec) in enumerate(pool.imap_unordered(fit_one, tasks), 1):
            if k % 50 == 0 or k == len(tasks):
                print(f"    {k}/{len(tasks)}  {e} {tag} rep {rep} {sec:.0f}s  wall {time.perf_counter() - w0:.0f}s",
                      flush=True)



def param_rows(base, draws, pn, meta, truth, mc):
    rows = []
    for nm in pn + (("d3",) if "lam" in pn else ()):
        s = B.d3_from_lam(mc, draws[:, pn.index("lam")]) if nm == "d3" else draws[:, pn.index(nm)]
        tv = truth[nm]
        dg = meta["diag"]["lam" if nm == "d3" else nm]
        row = {**base, "param": nm, "true": tv, "mean": s.mean(), "median": np.median(s), "sd": s.std(ddof=1),
               "rhat": dg["rhat"], "ess_bulk": dg["ess_bulk"], "ess_tail": dg.get("ess_tail", np.nan)}
        for lv in LEVELS:
            lo, hi = np.quantile(s, [(1 - lv) / 2, (1 + lv) / 2])
            row[f"cov_{int(lv * 100)}"] = float(lo <= tv <= hi)
            row[f"w_{int(lv * 100)}"] = hi - lo
        rows.append(row)
    return rows


def summarise(df, keys):
    sm = df.groupby(keys, sort=False).agg(
        n=("rep", "size"), n_converged=("converged", "sum"), true=("true", "first"), post_mean=("mean", "mean"),
        bias=("err", "mean"), rmse=("err", lambda e: np.sqrt((e ** 2).mean())), cov_50=("cov_50", "mean"),
        cov_90=("cov_90", "mean"), cov_95=("cov_95", "mean"), ci95_width=("w_95", "mean"),
        max_rhat=("rhat", "max"), min_ess_bulk=("ess_bulk", "min")).reset_index()
    sm["rel_bias"] = sm["bias"] / sm["true"]
    sm["rel_rmse"] = sm["rmse"] / sm["true"]
    sm["rel_ci95_width"] = sm["ci95_width"] / sm["true"]
    return sm


def interval_summary(feat, keys, cols):
    
    g = feat.groupby(keys, sort=False)[cols]
    m = g.mean().add_suffix("_mean")
    lo = g.quantile(0.025).add_suffix("_q025")
    hi = g.quantile(0.975).add_suffix("_q975")
    out = pd.concat([m, lo, hi], axis=1)
    return out[[f"{c}_{s}" for c in cols for s in ("mean", "q025", "q975")]].reset_index()


def eval_exp(exp):
    cfgs = exp_configs(exp)
    out = OUT / exp / "eval"
    out.mkdir(parents=True, exist_ok=True)
    if exp == "A":
        _, Nall, i0all, logdall = load_layouts()
    else:
        _, Nm, i0m, logdm = main_layout()
    rows, diag, feats = [], [], []
    for c in cfgs:
        mc = B.spec(c["model"])[1]
        truth = {**c["theta"], "d3": c["d3"]}
        z = np.load(dataset_path(exp, c) / "datasets.npz")
        Is_all, peak_all = z["Is"], z["peak_alarm"]
        keys = {"tag": c["tag"], "model": c["model"], "memory": c["memory"], "strength": c["strength"],
                "eta_true": c["theta"]["eta"], "d3_true": c["d3"]}
        if exp == "B":
            keys = {"cell": c["cell"], "bt": c["theta"]["bt"], "a0": c["theta"]["a0"], "a1": c["theta"]["a1"],
                    "main_cell": c["main_cell"], **keys}
        for r in range(Is_all.shape[0]):
            N, i0, logd = (Nall[r], int(i0all[r]), logdall[r]) if exp == "A" else (Nm, i0m, logdm)
            feats.append({**keys, "rep": r, "layout": r if exp == "A" else 0, "realised_A": float(peak_all[r]),
                          **dataset_features(Is_all[r], N, logd, i0, c["theta"])})
        fd = fit_dir(exp, c)
        files = sorted(fd.glob("rep_*.json"))
        if not files:
            print(f"  {exp} {c['tag']}: no fits in {fd}", flush=True)
        for fj in files:
            meta = json.load(open(fj))
            zz = np.load(fj.with_suffix(".npz"))
            pn = tuple(str(x) for x in zz["names"])
            base = {**keys, "rep": meta["rep"], "converged": B.converged(meta)}
            diag.append({**base, "seconds": meta["seconds"], "max_rhat": meta["max_rhat"],
                         "min_ess_bulk": meta["min_ess_bulk"], "min_ess_tail": meta["min_ess_tail"]})
            rows += param_rows(base, zz["draws"], pn, meta, truth, mc)
    df, dd, ft = pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(feats)
    df["err"] = df["mean"] - df["true"]
    df.to_csv(out / "detail.csv", index=False)
    dd.to_csv(out / "diagnostics.csv", index=False)
    ft.to_csv(out / "dataset_features.csv", index=False)
    fcols = ["attack_rate", "peak_day", "realised_A", "between_share", "arrival_sd"]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)

    if exp == "A":
        cfgkeys = ["tag", "model", "memory", "strength", "eta_true"]
        sm = summarise(df, cfgkeys + ["param"])
        sm.to_csv(out / "summary_by_config.csv", index=False)
        pool = summarise(df, ["model", "memory", "strength", "param"])
        pool.to_csv(out / "summary_pooled_eta.csv", index=False)
        interval_summary(ft, cfgkeys, fcols).to_csv(out / "features_by_config.csv", index=False)
        
        eta = df[df["param"] == "eta"][["tag", "rep", "converged", "mean", "w_95", "cov_95"]]
        eta.merge(ft, on=["tag", "rep"]).to_csv(out / "eta_vs_layout.csv", index=False)
        print("A: eta by config")
        print(sm[sm["param"] == "eta"][["tag", "n", "n_converged", "bias", "rmse", "cov_95", "ci95_width"]]
              .round(4).to_string(index=False))
        print("\nA: coverage pooled over eta")
        print(pool.pivot_table(index=["model", "memory", "strength"], columns="param", values="cov_95",
                               sort=False).round(3).to_string())
    else:
        cellkeys = ["cell", "bt", "a0", "a1", "main_cell"]
        sm = summarise(df, cellkeys + ["param"])
        sm.to_csv(out / "summary_by_cell.csv", index=False)
        interval_summary(ft, cellkeys, fcols).to_csv(out / "features_by_cell.csv", index=False)
        print("B: features by cell (mean)")
        print(ft.groupby(cellkeys, sort=False)[fcols].mean().round(3).to_string())
        print("\nB: relative RMSE / coverage / relative CI width")
        for v in ("rel_rmse", "cov_95", "rel_ci95_width"):
            print(f"\n{v}")
            print(sm.pivot_table(index=["bt", "a0", "a1"], columns="param", values=v, sort=False).round(3).to_string())
    if len(dd):
        print(f"\n{exp}: fits={len(dd)}  converged {dd['converged'].mean():.3f}  "
              f"median min bulk ESS {dd['min_ess_bulk'].median():.0f}  median sec {dd['seconds'].median():.1f}")
    print(f"-> {out}", flush=True)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["make", "fit", "eval"])
    p.add_argument("--exp", choices=["A", "B", "all"], default="all")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--n_rep", type=int, default=N_REP)
    a = p.parse_args()
    exps = ["A", "B"] if a.exp == "all" else [a.exp]
    if a.step == "make":
        for e in exps:
            (make_A if e == "A" else make_B)()
    elif a.step == "fit":
        fit(exps, a.shard, a.shards, a.n_rep)
    else:
        for e in exps:
            eval_exp(e)


if __name__ == "__main__":
    main()
