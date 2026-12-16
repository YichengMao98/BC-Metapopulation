# Spatially structured risk perception for behavioural change in metapopulation epidemic models

Code for Mao and Deardon, *Spatially structured risk perception for behavioural change in metapopulation epidemic models*.

## Requirements

Python 3.11 with `numpy`, `scipy`, `pandas`, `numba` and `matplotlib`.

## Files

| File | Purpose |
|---|---|
| `mcmc_core.py` | Adaptive Metropolis sampler, initialisation, R-hat, ESS and WAIC |
| `bc_models.py` | Simulation study: models, priors, likelihoods and simulator |
| `sim_01_make_configs.py` | Patch layout, population and calibration of κ |
| `sim_02_make_datasets.py` | Simulates 100 epidemics per scenario |
| `sim_03_fit.py` | Fits each model to each simulated epidemic |
| `sim_04_eval.py` | Parameter recovery, WAIC selection and convergence summaries |
| `sim_05_ppc.py` | Posterior predictive checks and WIS for the misspecification study |
| `sim_si_add.py` | Supplementary simulations S1 (random layouts) and S2 (transmission dynamics) |
| `cull_models.py` | FMD application: transmission and culling models |
| `fmd_01_fit.py` | Fits the transmission model and all culling models |
| `fmd_02_ppc.py` | Posterior predictive checks for the FMD application |
| `fmd_SI_models.py`, `fmd_SI_01_fit.py`, `fmd_SI_02_ppc.py` | Supplementary Section S4 (time-varying spark and culling step) |
| `plot.ipynb` | All figures in the paper and supplement |
| `data/` | Processed Cumbria farm and parish data |

## Usage

```bash
export BCILM_ROOT=$(pwd)/output

# Simulation study
python sim_01_make_configs.py
python sim_02_make_datasets.py
python sim_03_fit.py
python sim_04_eval.py
python sim_05_ppc.py

# Supplementary simulations
python sim_si_add.py make
python sim_si_add.py fit
python sim_si_add.py eval

# FMD application
python fmd_01_fit.py
python fmd_02_ppc.py
python fmd_SI_01_fit.py
python fmd_SI_02_ppc.py
```

Then run `plot.ipynb` to produce the figures.
