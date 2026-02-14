# CTGAN–GNN–TCN Fraud Detection (Reproducible Repo Scaffold)

This repository implements a **leakage-safe** fraud detection pipeline inspired by a **CTGAN → structure-aware assignment → GNN + TCN** workflow.

It is designed to be:
- **Reproducible** (single config file, seeded runs, deterministic splits)
- **Leakage-safe** by default (time-based split; graph edges for *train only* during training)
- **Extensible** (ablation switches for: no augmentation, tabular-only augmentation, structure-aligned augmentation)

> Dataset: **IEEE-CIS Fraud Detection** (Kaggle). You must download it yourself due to license terms.

---

## 1) Quickstart

### A) Create environment
Python 3.10+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **PyTorch Geometric** installation is platform-specific. Follow the official guide:
> https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

### B) Put the dataset in the expected location
Download from Kaggle (IEEE-CIS Fraud Detection) and place:
```
data/raw/train_transaction.csv
data/raw/train_identity.csv
data/raw/test_transaction.csv
data/raw/test_identity.csv
```

### C) Preprocess + split
```bash
python main.py preprocess --config configs/default.yaml
```

### D) Train CTGAN on training split only
```bash
python main.py train-ctgan --config configs/default.yaml
```

### E) Generate + filter + structure-align synthetic fraud for training
```bash
python main.py augment --config configs/default.yaml
```

### F) Train model (two-stage by default: GNN then TCN on frozen GNN embeddings)
```bash
python main.py train --config configs/default.yaml
```

### G) Evaluate + stress tests
```bash
python main.py eval --config configs/default.yaml
python main.py stress --config configs/default.yaml
```

---

## 2) What’s implemented

### Data & splits
- Time-based split using `TransactionDT` (train/val/test windows)
- Leakage-safe graph building (train graph only during training)
- Feature handling:
  - numeric: robust scaling + missing indicators
  - categorical: frequency-based encoding (with OOV bucket) + one-hot option

### CTGAN augmentation
- Train CTGAN on training split only
- Generate minority (fraud) samples with *operational context conditioning*
- Validity filters:
  - domain constraints (ranges, non-negativity)
  - category membership (OOV control)
  - motif plausibility (co-occurrence thresholds on key identifiers)
- Structure-aligned assignment:
  - assign synthetic rows to plausible entities (e.g., `card1`) and timestamps using empirical inter-arrival distributions
  - update **training sequences** and **training graph edges only**

### Models
- Heterogeneous GNN (HeteroGraphSAGE) over:
  - transaction nodes + identifier nodes (card/email/device/addr/etc.)
- Temporal Convolutional Network (TCN) over per-entity sequences (default: per `card1`)
- Calibration + low-FPR metrics:
  - AUPRC, AUROC
  - Recall@{0.1%,0.5%,1%}FPR
  - ECE, Brier Score
- Stress tests:
  - feature masking, additive noise, edge dropout

---

## 3) Reproducibility notes
All run parameters live in `configs/default.yaml`. Every command:
- logs config snapshot
- sets `seed`
- writes artifacts to `artifacts/<run_id>/`

---

## 4) Citation
If you use this code scaffold in a paper/project, cite:
- IEEE-CIS dataset page (Kaggle)
- SDV/CTGAN (if used)
- PyTorch Geometric (if used)

---

## 5) License
MIT (see `LICENSE`).
