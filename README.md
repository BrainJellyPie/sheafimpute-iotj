# SheafImpute

Code for the experiments of **SheafImpute**, an imputation method for heterogeneous IoT sensor networks built on a learned space-time cellular sheaf, a two-scale sheaf Gaussian Markov random field (GMRF), and a temporal refiner.

This repository contains the experiment code only. Datasets, trained models, and results are not included; the scripts below rebuild everything from the public datasets.

## Contents

| File | Purpose |
|---|---|
| `data.py` | Loading, standardization, windowing, sensor graphs, missing patterns (point, node outage, modality outage), and natural gaps for the nine networks |
| `sheaf_model.py` | Space-time cellular sheaf, sheaf GMRF and two-scale GMRF, PCG solver, implicit gradients, perturbation sampling with Rao-Blackwellized variances, temporal refiner |
| `sheafimpute.py` | Training of the GMRF, variance calibration, refiner training, and inference |
| `baselines_classic.py` | Linear interpolation, SoftImpute, Gaussian conditional model |
| `deep_baselines.py` | BRITS, SAITS, TimesNet, iTransformer, ImputeFormer (PyPOTS) and GRIN (official model code) |
| `common.py` | Evaluation masks, metrics (MAE, RMSE, CRPS, coverage), result I/O, time and memory meter |
| `run_shrink_sweep.py` | Validation sweep of the shrinkage weight of the restriction maps |
| `run_all_sheaf_experiments.py` | SheafImpute, Sheaf-GMRF, ablations, feature propagation, and the classical baselines for one dataset and seed |
| `uncertainty_study.py` | Coverage and CRPS after each processing step, number of samples, variance scale, Student's t-distribution, and distance-dependent intervals for GRIN |
| `measure_cost.py` | Time and peak memory of one method on one network |
| `aggregate.py` | Collects all result files into summary arrays and tables |
| `analysis.py` | Block-bootstrap confidence intervals and the contributions of sensor types and long gaps |
| `run_all.sh` | Runs the complete experiment pipeline |

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

GRIN is run with the model code released by its authors. Clone it into `third_party/grin` (or set `GRIN_ROOT` to another location):

```bash
git clone https://github.com/Graph-Machine-Learning-Group/grin.git third_party/grin
```

## Datasets

All networks are public. Place the files under `datasets/` (or set `SHEAF_DATA`) with the following layout:

```
datasets/
  mhealth/MHEALTH.npz
  beijing/PRSA_Data_20130301-20170228/*.csv
  pems08/PEMS08.npz
  pems08/PEMS08.csv
  pemsd7/PeMSD7_V_228.csv
  pemsd7/PeMSD7_W_228.csv
  pemsd7/PeMSD7_M_Station_Info_228.csv
  pemsd7l/PeMSD7_V_1026.csv
  pemsd7l/PeMSD7_W_1026.csv
  opportunity/S1-ADL1.dat ... S4-Drill.dat
  kdd/kdd_cup_2018_dataset_with_missing_values.tsf
  pemsbay/PEMS-BAY.h5
  pemsbay/adj_mx_bay.pkl
```

| Network (`name`) | Source |
|---|---|
| MHEALTH (`mhealth`) | `data/LOSO/MHEALTH.npz` from https://github.com/arturjordao/WearableSensorData (5-second windows of the leave-one-subject-out protocol) |
| Beijing-AQ (`beijing`) | Beijing Multi-Site Air Quality data, UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data (folder `PRSA_Data_20130301-20170228`) |
| PEMS08 (`pems08`) | `data/PEMS08/PEMS08.npz` and `data/PEMS08/PEMS08.csv` from https://github.com/guoshnBJTU/ASTGNN |
| PeMSD7, PeMSD7(L) (`pemsd7`, `pemsd7l`) | `dataset/PeMSD7_Full.zip` from https://github.com/VeritasYin/STGCN_IJCAI-18 (the `228` files and the `1026` files) |
| OPPORTUNITY (`opportunity`) | OPPORTUNITY Activity Recognition, UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition (24 `.dat` files) |
| London-AQ, Beijing-KDD (`london`, `kddbj`) | KDD Cup 2018 dataset with missing values, Monash Time Series Forecasting Repository, https://zenodo.org/records/4656719 |
| PEMS-BAY (`pemsbay`) | `PEMS-BAY.h5` (speed) and `data/sensor_graph/adj_mx_bay.pkl` linked from https://github.com/liyaguang/DCRNN |

The suffix `_t96` selects windows of 96 steps, for example `beijing_t96`. The first call of `data.load(<name>)` builds a preprocessed cache in `cache/` (or `SHEAF_CACHE`).

## Running the experiments

```bash
bash run_all.sh
```

The script covers

1. the shrinkage sweep on validation data (`run_shrink_sweep.py <dataset> 0`),
2. SheafImpute, Sheaf-GMRF, all ablations, and the classical baselines on the four networks of the main comparison (`--abl`, `--core`, `--extra`), and the deep baselines (BRITS, SAITS, and GRIN with three seeds; TimesNet, iTransformer, and ImputeFormer with one seed),
3. the networks with different channel sets or long natural gaps, the larger networks, and the windows of 96 steps (`--core`),
4. the contributions of sensor types and long gaps (`--types`),
5. the analysis of the predictive distribution (`uncertainty_study.py`),
6. time and memory (`measure_cost.py`),

and finally collects all results with `aggregate.py` and `analysis.py`. Single steps can be run directly, for example

```bash
python run_all_sheaf_experiments.py opportunity 0 --core
python deep_baselines.py pems08 GRIN 1
python uncertainty_study.py beijing 0
```

Results are written to `results/<dataset>/<method>__s<seed>.json` (or `SHEAF_RESULTS`). Each file holds one entry per setting, for example `node@0.3` for node outages with probability 30%, `gaps@0` for natural gaps, and `roll|node@0.3` for overlapping test windows. Evaluation masks depend only on the dataset, missing pattern, rate, and seed, so every method is scored on identical masks.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `SHEAF_DATA` | `./datasets` | Dataset root |
| `SHEAF_CACHE` | `./cache` | Preprocessed data and checkpoints |
| `SHEAF_RESULTS` | `./results` | Result files |
| `GRIN_ROOT` | `./third_party/grin` | GRIN code |
| `SHEAF_DEVICE` | `cuda` if available, else `cpu` | Device for the PyPOTS baselines |
| `SHEAF_THREADS` | unset | Number of PyTorch threads |
