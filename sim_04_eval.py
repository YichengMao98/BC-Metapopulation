import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from bc_models import ESS_MIN, MODELS, RHAT_MAX, converged, d3_from_lam, fit_models, spec

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()
LEVELS = (0.5, 0.9, 0.95)
NEW = ("eta", "kappa", "lam", "d3")


def param_rows(base, draws, pn, meta, truth):
    rows = []
    for nm in pn + (("d3",) if "lam" in pn else ()):
        s = d3_from_lam(spec(base["fit_model"])[1], draws[:, pn.index("lam")]) if nm == "d3" else draws[:, pn.index(nm)]
        tv = truth.get(nm, np.nan)
        row = {**base, "param": nm, "true": tv, "mean": s.mean(), "median": np.median(s), "sd": s.std(ddof=1),
               "rhat": meta["diag"]["lam" if nm == "d3" else nm]["rhat"],
               "ess_bulk": meta["diag"]["lam" if nm == "d3" else nm]["ess_bulk"]}
        for lv in LEVELS:
            lo, hi = np.quantile(s, [(1 - lv) / 2, (1 + lv) / 2])
            row[f"cov_{int(lv * 100)}"] = float(lo <= tv <= hi) if np.isfinite(tv) else np.nan
            row[f"w_{int(lv * 100)}"] = hi - lo
        rows.append(row)
    return rows


def summarise(df, keys):
    sm = df.groupby(keys, sort=False).agg(
        n=("rep", "size"), true=("true", "first"), post_median=("median", "mean"), bias=("err", "mean"),
        rmse=("err", lambda e: np.sqrt((e ** 2).mean())), cov_50=("cov_50", "mean"), cov_90=("cov_90", "mean"),
        cov_95=("cov_95", "mean"), ci95_width=("w_95", "mean"), max_rhat=("rhat", "max"),
        min_ess=("ess_bulk", "min")).reset_index()
    sm["rel_bias"] = sm["bias"] / sm["true"]
    return sm


def main():
    cfgs = json.load(open(ROOT / "configs" / "sim_configs.json"))["configs"]
    rows, diag, wrows = [], [], []
    for c in cfgs:
        truth = {**c["theta"], "d3": c["d3"]}
        for m in fit_models(c):
            for fj in sorted((ROOT / "sim" / c["tag"] / "fits" / m).glob("rep_*.json")):
                meta = json.load(open(fj))
                z = np.load(fj.with_suffix(".npz"))
                pn = tuple(str(x) for x in z["names"])
                base = {"index": c["index"], "tag": c["tag"], "gen_model": c["model"], "fit_model": m,
                        "memory": c["memory"], "strength": c["strength"], "eta_true": c["theta"].get("eta", np.nan),
                        "misspec": c["misspec"], "rep": meta["rep"], "converged": converged(meta)}
                diag.append({**base, "seconds": meta["seconds"], "max_rhat": meta["max_rhat"],
                             "min_ess_bulk": meta["min_ess_bulk"], "min_ess_tail": meta["min_ess_tail"]})
                wrows.append({**base, "waic": meta["waic"], "p_waic": meta["p_waic"]})
                rows += param_rows(base, z["draws"], pn, meta, truth)
    df, dd, wd = pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(wrows)
    df["err"] = df["mean"] - df["true"]
    out = ROOT / "sim" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "detail.csv", index=False)
    dd.to_csv(out / "diagnostics.csv", index=False)
    wd.to_csv(out / "waic_detail.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)

    s1 = df[(df["fit_model"] == df["gen_model"]) & (df["gen_model"] != "baseline")]
    sm = summarise(s1, ["index", "tag", "gen_model", "memory", "strength", "eta_true", "param"])
    sm.to_csv(out / "s1_summary_by_config.csv", index=False)
    new = sm[sm["param"].isin(NEW)]
    new.to_csv(out / "s1_new_params.csv", index=False)
    pool = summarise(s1, ["gen_model", "memory", "strength", "param"])
    pool.to_csv(out / "s1_by_model_memory_strength.csv", index=False)
    print("Section 1: eta by model / memory / strength / eta")
    print(new[new["param"] == "eta"][["gen_model", "memory", "strength", "eta_true", "bias", "rmse", "cov_95",
                                      "ci95_width"]].round(4).to_string(index=False))
    print("\nSection 1: pooled over eta")
    print(pool.pivot_table(index=["gen_model", "memory", "strength"], columns="param", values="cov_95").round(3).to_string())
    print()
    print(pool.pivot_table(index=["gen_model", "memory", "strength"], columns="param", values="bias").round(4).to_string())

    s2 = wd[wd["misspec"]].copy()
    ok = s2[s2["converged"]]
    best = ok.loc[ok.groupby(["gen_model", "rep"])["waic"].idxmin(), ["gen_model", "rep", "fit_model"]]
    sel = pd.crosstab(best["gen_model"], best["fit_model"], normalize="index").reindex(index=MODELS, columns=MODELS,
                                                                                      fill_value=0.0)
    ref = ok[ok["fit_model"] == ok["gen_model"]].set_index(["gen_model", "rep"])["waic"]
    s2["dwaic"] = s2["waic"].to_numpy() - ref.reindex(pd.MultiIndex.from_frame(s2[["gen_model", "rep"]])).to_numpy()
    dwm = s2[s2["converged"]].pivot_table(index="gen_model", columns="fit_model", values="dwaic",
                                          aggfunc="mean").reindex(index=MODELS, columns=MODELS)
    conv = s2.pivot_table(index="gen_model", columns="fit_model", values="converged", aggfunc="mean").reindex(
        index=MODELS, columns=MODELS)
    mis = summarise(df[df["misspec"] & df["converged"] & df["param"].isin(("eta", "d3", "kappa"))
                       & (df["gen_model"] != "baseline")], ["gen_model", "fit_model", "param"])
    sel.to_csv(out / "s2_selection.csv")
    dwm.to_csv(out / "s2_delta_waic.csv")
    conv.to_csv(out / "s2_convergence.csv")
    mis.to_csv(out / "s2_misspec_params.csv", index=False)
    print("\nSection 2: WAIC selection rate (rows generating model, columns fitted model)")
    print(sel.round(2).to_string())
    print("\nSection 2: mean WAIC difference from the generating model")
    print(dwm.round(1).to_string())
    print(f"\nSection 2: share of converged fits (R-hat <= {RHAT_MAX}, bulk and tail ESS >= {ESS_MIN})")
    print(conv.round(2).to_string())
    print("\nSection 2: eta and D3 under misspecification")
    print(mis[mis["param"] != "kappa"].pivot_table(index=["gen_model", "fit_model"], columns="param",
                                                   values=["bias", "cov_95"]).round(3).to_string())
    print(f"\nfits={len(dd)}  converged {dd['converged'].mean():.3f}  "
          f"R-hat>{RHAT_MAX}: {(dd['max_rhat'] > RHAT_MAX).mean():.3f}  "
          f"median ESS {dd['min_ess_bulk'].median():.0f}  median sec {dd['seconds'].median():.1f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
