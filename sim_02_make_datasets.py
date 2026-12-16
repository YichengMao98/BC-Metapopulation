import hashlib
import json
import os
from pathlib import Path

import numpy as np

from bc_models import N_REP, T_MAX, sim_theta, simulate, spec

BASE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BCILM_ROOT", BASE / "output")).resolve()


def stable_seed(*items):
    return int(hashlib.sha256("|".join(map(str, items)).encode()).hexdigest(), 16) % (2**31 - 1)


def main():
    cfgs = json.load(open(ROOT / "configs" / "sim_configs.json"))["configs"]
    z = np.load(ROOT / "configs" / "cities.npz")
    N, logd, i0 = z["N"], z["logd"], int(z["i0"])
    for c in cfgs:
        ac, mc = spec(c["model"])
        th = sim_theta(c["theta"])
        sims = [simulate(th, ac, mc, N, logd, i0, T_MAX, stable_seed(c["tag"], r)) for r in range(N_REP)]
        Is = np.stack([s[0] for s in sims]).astype(np.int64)
        peak = np.array([s[1].max() for s in sims])
        out = ROOT / "sim" / c["tag"]
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "datasets.npz", Is=Is, peak_alarm=peak)
        ar = Is.sum((1, 2)) / N.sum()
        print(f"[{c['index']:2d}] {c['tag']:28s} AR {ar.mean():.3f} sd {ar.std():.3f}  peak A {peak.mean():.2f}  "
              f"peak day {Is.sum(2).argmax(1).mean():.1f}  cities {(Is.sum(1) > 0).sum(1).min()}", flush=True)


if __name__ == "__main__":
    main()
