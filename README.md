# StarS

Official implementation code for the paper:

**Improving Socially Appropriate Robot Action Generations Using Recommender Systems**

This repository contains the reusable training code for the recommender-system experiments on **MannersDB+** and **SocNav1**. 
## Scope

The code supports two experimental pipelines:

- **MannersDB+**: tabular multi-task collaborative filtering for socially appropriate robot action ratings.
- **SocNav1**: graph-based collaborative filtering over social navigation scenes.

Implemented MannersDB+ backbones:

- MLP
- DCNv2
- ResMLP
- FT-Transformer
- GRACE-inspired autoencoder

Implemented SocNav1 graph backbones:

- GCN
- GAT
- GraphSAGE
- GIN
- RGCN
- GGNN

## What Is Not Included

The datasets are **not included** in this repository.

You must obtain/place the datasets locally:

- **MannersDB+**
- **SocNav1**


## Repository Layout

```text
src/stars/
  manners/core.py      # MannersDB+ data loading, models, training, nested CV
  socnav/core.py       # SocNav1 graph construction, GNNs, training, nested CV

scripts/
  run_manners.py              # run one MannersDB+ experiment config
  run_socnav.py               # run one SocNav1 experiment config
  smoke_test_backbones.py     # fast forward-pass checks for all backbones
  run_all_smoke_experiments.py

configs/
  manners/
  socnav/

tests/
  test_imports.py
  test_backbones.py
```

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install pytest
```

Install the appropriate PyTorch build for your machine if needed.


## Dataset Placement

The default config files expect the datasets to be placed next to this repository directory:

```text
parent-directory/
  Repo/
  MannersDBPlus_ProlificIDs/
  SocNav1-master/
```


If your datasets are elsewhere, edit the `data` paths in the relevant JSON files under `configs/`.

## Quick Tests

Run import and model-construction tests:

```bash
python3.12 -m pytest
```

Run a fast forward-pass smoke test for every backbone:

```bash
python3.12 scripts/smoke_test_backbones.py
```


## Data-Level Smoke Experiments

To verify that every backbone can run end-to-end on the local datasets with tiny settings:

```bash
python3.12 scripts/run_all_smoke_experiments.py --dataset all
```

Or run one dataset group:

```bash
python3.12 scripts/run_all_smoke_experiments.py --dataset manners
python3.12 scripts/run_all_smoke_experiments.py --dataset socnav
```

Smoke outputs are written under `outputs/`, which is ignored by Git.

## Running Individual Experiments

MannersDB+:

```bash
python3.12 scripts/run_manners.py --config configs/manners/fttransformer.json
```

SocNav1:

```bash
python3.12 scripts/run_socnav.py --config configs/socnav/gat.json
```

For paper-scale runs, increase the number of folds, training fractions, and epoch grids in the corresponding config files.

