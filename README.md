# SheafImpute

Code for the experiments of **SheafImpute**, an imputation method for heterogeneous IoT sensor networks built on a learned space-time cellular sheaf, a two-scale sheaf Gaussian Markov random field (GMRF), and a temporal refiner.

This repository contains the experiment code only. Datasets, trained models, and results are not included; the scripts below rebuild everything from the public datasets.

## Contents

| File | Purpose |
|---|---|
| `data.py` | Loading, standardization, windowing, sensor graphs, and missing patterns (point, node outage, modality outage) for the four networks |
| `sheaf_model.py` | Space-time cellular sheaf, sheaf GMRF and two-scale GMRF, PCG solver, implicit gradients, perturbation sampling with Rao-Blackwellized variances, temporal refiner |
| `sheafimpute.py` | Training of the GMRF, variance calibration, refiner training, and inference |
| `baselines_classic.py` | Linear interpolation, SoftImpute, Gaussian conditional model |
| `deep_baselines.py` | BRITS, SAITS, TimesNet, iTransformer, ImputeFormer (PyPOTS) and GRIN (official model code) |
| `common.py` | Evaluation masks, metrics (MAE, RMSE, CRPS, coverage), result I/O |
| `run_shrink_sweep.py` | Validation sweep of the shrinkage weight of the restriction maps |
| `run_all_sheaf_experiments.py` | SheafImpute, Sheaf-GMRF, ablations, feature propagation, and the classical baselines for one dataset and seed |
| `aggregate.py` | Collects all result files into summary arrays and tables |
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

All four networks are public. Place the files under `datasets/` (or set `SHEAF_DATA`) with the following layout:

```
datasets/
  mhealth/MHEALTH.npz
  beijing/PRSA_Data_20130301-20170228/*.csv
  pems08/PEMS08.npz
  pems08/PEMS08.csv
  pemsd7/PeMSD7_V_228.csv
  pemsd7/PeMSD7_W_228.csv
  pemsd7/PeMSD7_M_Station_Info_228.csv
```

| Network | Source |
|---|---|
| MHEALTH | `data/LOSO/MHEALTH.npz` from https://github.com/arturjordao/WearableSensorData (5-second windows of the leave-one-subject-out protocol) |
| Beijing-AQ | Beijing Multi-Site Air Quality data, UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data (folder `PRSA_Data_20130301-20170228`) |
| PEMS08 | `data/PEMS08/PEMS08.npz` and `data/PEMS08/PEMS08.csv` from https://github.com/guoshnBJTU/ASTGNN |
| PeMSD7 | `dataset/PeMSD7_Full.zip` from https://github.com/VeritasYin/STGCN_IJCAI-18 (unzip and keep the three `228` files) |

The first call of `data.load(<name>)` builds a preprocessed cache in `cache/` (or `SHEAF_CACHE`).

## Running the experiments

```bash
bash run_all.sh
```

The script runs, for every network,

1. the shrinkage sweep on validation data (`run_shrink_sweep.py <dataset> 0`),
2. SheafImpute, Sheaf-GMRF, all ablations, and the classical baselines for seed 0 (`--abl`),
3. the same methods for seeds 1 and 2 (`--core`) and the remaining GMRF ablation variants (`--extra`),
4. the deep baselines (BRITS, SAITS, and GRIN with three seeds; TimesNet, iTransformer, and ImputeFormer with one seed),

and finally aggregates all results with `aggregate.py`. Single steps can be run directly, for example

```bash
python run_all_sheaf_experiments.py mhealth 0 --abl
python deep_baselines.py pems08 GRIN 1
```

Results are written to `results/<dataset>/<method>__s<seed>.json` (or `SHEAF_RESULTS`). Evaluation masks depend only on the dataset, missing pattern, rate, and seed, so every method is scored on identical masks.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `SHEAF_DATA` | `./datasets` | Dataset root |
| `SHEAF_CACHE` | `./cache` | Preprocessed data and checkpoints |
| `SHEAF_RESULTS` | `./results` | Result files |
| `GRIN_ROOT` | `./third_party/grin` | GRIN code |
| `SHEAF_DEVICE` | `cuda` if available, else `cpu` | Device for the PyPOTS baselines |
| `SHEAF_THREADS` | unset | Number of PyTorch threads |
