import json
import os
from pathlib import Path

import numpy as np

from bc_models import ALARM_MODELS, STRENGTH, calibrate_kappa, configs, gen_coords, gen_pop, lam_from_d3, log_dist, \
    memory_levels, peak_alarm, spec

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()


def main():
    out = ROOT / "configs"
    out.mkdir(parents=True, exist_ok=True)
    coords = gen_coords()
    N = gen_pop()
    i0 = int(np.argmax(N))
    logd = log_dist(coords)
    np.savez(out / "cities.npz", coords=coords, logd=logd, N=N, i0=i0)
    print(f"cities: N max {N.max()} min {N.min()} total {N.sum()}  seed city {i0}")
    kappas = {}
    for model in ALARM_MODELS:
        mc = spec(model)[1]
        for mem, d3 in memory_levels(model).items():
            lam = lam_from_d3(mc, d3) if mc > 0 else 0.0
            for strength, target in STRENGTH.items():
                k = calibrate_kappa(model, lam, target, N, logd, i0)
                kappas[f"{model}_{mem}_{strength}"] = k
                print(f"  {model} {mem:5s} D3={d3:.2f} lam={lam:.3f}  {strength:6s} peak A {target:.2f}  kappa={k:.5f}  "
                      f"check {peak_alarm(model, k, lam, N, logd, i0):.3f}", flush=True)
    cfgs = [{"index": k, **c} for k, c in enumerate(configs(kappas))]
    with open(out / "sim_configs.json", "w") as fh:
        json.dump({"kappas": kappas, "configs": cfgs}, fh, indent=1)
    print(f"{len(cfgs)} configs -> {out / 'sim_configs.json'}")


if __name__ == "__main__":
    main()
