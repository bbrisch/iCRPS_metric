# iCRPS: An Interpretable Holistic Metric for Joint Accuracy and Uncertainty Assessment in PHM Prognostic Evaluation

Code and experiments for the paper *iCRPS: An Interpretable Holistic Metric for Joint Accuracy and Uncertainty Assessment in PHM Prognostic Evaluation*.

The paper proposes the Interpretable CRPS (iCRPS), an extension of the Continuous Ranked Probability Score for prognostics. It does two things that the standard CRPS does not:

1. **Generalization.** The ground truth is allowed to be a probability distribution instead of a single value, so the same formulation covers PD–Point, Point–Point and PD–PD comparisons:

   $$iCRPS(F_X, F_Y) = ∫ \big(F_X(x) − F_Y(x)\big)² dx$$

2. **Decomposition.** The score is split into an accuracy term (the area between the two means) and an uncertainty-sharpness term (the two tail areas), so it is possible to tell whether a bad score comes from bias or from a miscalibrated spread:

   $$iCRPS = iCRPS_{acc} + iCRPS_{unc}$$

This repository contains the fatigue crack growth simulator used as case study, the implementation of iCRPS and of the metrics it is benchmarked against (MAE, MSE, NLL, Jensen-Shannon divergence, Wasserstein-1), and the notebooks that reproduce the figures and tables of the paper.

## Repository layout

```
src/
  simulator.py            Paris-law crack growth model, Monte Carlo RUL sampling and lognormal fit
  metrics.py              MAE, MSE, NLL, CRPS, iCRPS decomposition, Jensen-Shannon, Wasserstein-1
  match_fns.py            Sweep routine to match a target mean, variance or CRPS
n.py                      Standalone simulator with process / output / mixed noise scenarios
sim_config.yml            Parameters for n.py
simulated_case.ipynb      Simulated case study (Sections 4 and 5 of the paper)
experimental_case.ipynb   C-MAPSS case study (Section 6)
```

The figures in the root folder are the ones created by the notebooks.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and requires Python 3.12 or newer.

```bash
uv sync
```

If you prefer pip, the dependencies are listed in `pyproject.toml` (numpy, scipy, pandas, matplotlib, seaborn, tables, tqdm, ipykernel).

## Usage

The core of the metric is in `src/metrics.py`. A minimal example:

```python
import src

basic_params = {'treshold': 100, 'C': 0.005, 'beta': 1.0, 'n': 1.3}
x_0 = 0.0000453999

sim = src.CrackSim(**basic_params)
GT_RUL, _ = sim.get_gt_RUL_from_w(x_0, w=0)

w_samples = src._draw_normal(0, 0.5, 1000, 42)
sim.sample_prognostics(x_0, w_samples)

print(src.MAE(GT_RUL, sim))
print(src.CRPS(GT_RUL, sim))
print(src.CRPS_decomposed(GT_RUL, sim))   # (total, accuracy, uncertainty)
```

`CRPS_decomposed` returns the total score together with its accuracy and uncertainty contributions. `JensenShannon` and `Wasserstein1` accept either a scalar or a `CrackSim` object as ground truth, which is how the PD–PD comparisons are computed.

The notebooks are meant to be run from top to bottom:

- `simulated_case.ipynb` reproduces the Monte Carlo crack growth figure, the equal-mean and equal-variance comparisons, the metric colour maps over the accuracy-uncertainty grid, the iso-iCRPS contour, the Point–Point and PD–PD cases, and the runtime benchmark.
- `experimental_case.ipynb` computes iCRPS for the AHSMM and LSTM predictions on the C-MAPSS FD001 subdataset, with baseline and noisy inputs. It also contains two additional implementations of the metric, `icrps_samples` for weighted sample sets and `icrps_discrete` for discrete PMFs.

The `rul_preds_experimental` folder with the prognostic outputs used by `experimental_case.ipynb` is not included here. It is available upon request.

## Citation

If you use this code, please cite the paper. The BibTeX entry will be added once the article is published.

## License

MIT, see `LICENSE`.

## Contributors

- Benjamin Brito Schiele ([@bbrisch](https://github.com/bbrisch))
- Leonardo Baldo ([@leonbaldo](https://github.com/leonbaldo))
- Jorge Garcia-Bustos ([@mp204](https://github.com/mp204))

## Acknowledgements

The work of Benjamin Brito Schiele and Nick Eleftheroglou has been funded by the IntelliWind Doctoral Network, granted under the Horizon Europe MSCA Doctoral Network programme, Grant agreement 101168725. The work of Leonardo Baldo is part of the project PNRR-NGEU, which has received funding from the MUR--DM 352/2022. The work of Jorge E. García Bustos has been supported by ANID-PFCHA/Doctorado Nacional/2022-21221213. This work was supported in part by ANID FONDECYT 1250036, Advanced Center for Electrical and Electronic Engineering, ANID Basal Project CIA250006.
