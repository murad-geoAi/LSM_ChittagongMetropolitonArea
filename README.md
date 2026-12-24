# Landslide susceptibility mapping in Chattogram, Bangladesh

Code and results for the study *Calibrated and Uncertainty-Aware Landslide Susceptibility Mapping Under Spatial Block Cross-Validation: A Case Study of Chattogram, Bangladesh* (manuscript under revision).

This version replaces the first analysis of February 2026. The dataset was rebuilt on one 30 m grid, the inventory was screened for positional quality, and all models are now evaluated by spatial block cross-validation. The first version is kept unchanged in [`archive/2026-02_first_version`](archive/2026-02_first_version); **its numbers should no longer be used**.

## Study design

| Item | Setting |
|---|---|
| Study area | 84.6 km², 94,022 cells of 30 m |
| Primary sample | 119 screened landslides and 151 non-landslide points |
| Factors | 14 candidates, 13 retained (terrain ruggedness index removed by VIF screening) |
| Models | Bayesian logistic regression (BLR), Gaussian process classifier (GPC), L2 logistic regression (LR-L2), random forest (RF), calibrated random forest (RF-cal) |
| Validation | Five spatial folds of 2 km blocks with 500 m separation; repeated random cross-validation for contrast only |
| Sensitivity | 20 non-landslide draws, 32 poorly located landslides, rainfall and soil layers, land-cover layers, road layer, 500 m distance rule |
| Seed | 20261108 |

## Main results

Performance on unseen spatial folds, with 95% bootstrap intervals (`results/tables/T_headline_spatial_oof_pretty.csv`):

| Model | AUC | Brier score | ECE |
|---|---|---|---|
| BLR | 0.715 (0.656–0.778) | 0.232 (0.202–0.263) | 0.143 (0.109–0.195) |
| **GPC (mapped)** | 0.812 (0.761–0.859) | 0.181 (0.160–0.202) | 0.073 (0.061–0.129) |
| LR-L2 | 0.736 (0.678–0.795) | 0.218 (0.192–0.245) | 0.141 (0.111–0.194) |
| RF | 0.846 (0.798–0.888) | 0.165 (0.146–0.185) | 0.069 (0.055–0.115) |
| RF-cal | 0.850 (0.802–0.889) | 0.160 (0.140–0.182) | 0.081 (0.059–0.128) |

- Only models with a posterior predictive distribution (BLR and GPC) were eligible for mapping. GPC had the lower Brier score of the two. RF-cal had higher point estimates than GPC; the differences in AUC and Brier score were not significant after adjustment for multiple comparisons.
- Random cross-validation overstated the AUC by 0.075–0.126.
- The epistemic uncertainty of the GPC was largely determined by the predicted probability and added little information about prediction errors.
- Landslides make up 44% of the sample. The predicted values are relative susceptibility for this sampling design and **not probabilities of landslide occurrence**.

![GPC susceptibility and epistemic standard deviation](paper_figures/Figure_08.png)

## Repository structure

| Folder | Content |
|---|---|
| `code/dataset` | Builds the 30 m factor grid, the non-landslide draws and the spatial folds (`d1` to `d8`) |
| `code/analysis` | Models, validation, uncertainty, maps and sensitivity analyses (`lsm_core.py` is the main module) |
| `code/figures` | Map and flowchart figures of the paper |
| `data` | Data dictionary and expected file layout; see [`data/README.md`](data/README.md) |
| `results` | Result tables (`T_*` main analysis, `S_*` sensitivity) and JSON summaries |
| `paper_figures` | Figures 1–15 |
| `archive` | First version of the repository |

## How to run

```bash
pip install -r requirements.txt
cd code/analysis
python 01_predictors.py
python 02_spatial_cv.py          # about 15 min on 8 cores
python 03_random_cv.py           # about 45 min
python 04_metrics.py
python 05_deploy_uncertainty.py
python 06_classes_scai_bivariate.py
python 07_explain.py             # about 25 min
python 08_context_figures.py
python 09_collect_results.py
```

Then run the sensitivity analyses: `10_vif_by_training_fold.py` and `11` to `19`, in numerical order. The analysis tables go to `results/tables`.

- **Data are needed first.** Place them as described in `data/README.md`, or set the environment variable `LSM_DATA` to their folder.
- Use the versions in `requirements.txt`. BLR and GPC give the same values with scikit-learn 1.5.2, but models tuned in inner folds change slightly (for example, the AUC of LR-L2 is 0.725 instead of 0.736).
- `code/analysis/additional_checks` holds separate checks. Their outputs are in `S_G_additional_checks_log.txt` and `S_H_additional_checks_log.txt`. For the test with separated inner folds, use `inner_buffer_serial.py`; the parallel run in `inner_buffer_and_landcover.py` did not apply the separation.
- `code/dataset` and most scripts in `code/figures` need GDAL (for example the Python of QGIS); `d2_grass.py` runs inside GRASS. Run `download_basemaps.py` before the map figures. Before Figure 14, run `recompute_gpc_draws.py`.

| Figure | Script |
|---|---|
| 1, 2, 3, 4, 5, 8, 9, 12, 14 | `code/figures/figNN_*.py` with the same number |
| 6, 7 | `code/analysis/04_metrics.py` |
| 10, 11 | `code/analysis/05_deploy_uncertainty.py` |
| 13 | `code/analysis/17_A_figures.py` |
| 15 | `code/analysis/07b_explain_figures.py` |

## Data sources

Landslide records: Rabby and Li (2020), NASA Cooperative Open Online Landslide Repository and other reports. Factors: SRTM, Landsat 8, Esri Sentinel-2 land cover, OpenStreetMap, CHIRPS and SoilGrids. Basemaps in the figures: Esri. These data remain under the terms of their providers.

## License

The code is released under the MIT License (see `LICENSE`).
