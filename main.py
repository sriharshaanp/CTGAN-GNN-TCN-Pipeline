from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from src.config import load_config, ensure_dir
from src.utils.seed import seed_everything
from src.utils.logging import log, save_json
from src.data.io import read_csv, write_parquet, read_parquet
from src.data.preprocess import preprocess_full, infer_feature_spec, fit_transform_features
from src.data.splits import time_based_split
from src.synth.ctgan_train import train_ctgan
from src.synth.filters import ValidityConfig
from src.synth.assign import AssignConfig
from src.synth.generate import MotifConfig, generate_filtered_assigned_fraud
from src.data.sequence_builder import build_sequences
from src.train.train_tcn import train_tcn, TrainConfig
from src.models.tcn import TCNConfig
from src.models.head import HeadConfig
from src.eval.metrics import compute_metrics
from src.eval.stress import feature_mask, additive_noise

def cmd_preprocess(cfg: dict) -> None:
    raw = Path(cfg["data"]["raw_dir"])
    proc = ensure_dir(cfg["data"]["processed_dir"])

    train_tx = read_csv(raw / "train_transaction.csv")
    train_id = read_csv(raw / "train_identity.csv")
    df = train_tx.merge(train_id, on="TransactionID", how="left")

    df = preprocess_full(
        df,
        label_col=cfg["data"]["label_col"],
        time_col=cfg["data"]["time_col"],
        amt_col=cfg["data"]["amount_col"],
        devtype_col="DeviceType" if "DeviceType" in df.columns else None,
        drop_cols=cfg["features"]["drop_cols"],
    )

    split = time_based_split(
        df,
        time_col=cfg["data"]["time_col"],
        train_frac=float(cfg["split"]["train_frac"]),
        val_frac=float(cfg["split"]["val_frac"]),
        test_frac=float(cfg["split"]["test_frac"]),
    )

    write_parquet(split.train, proc / "train.parquet")
    write_parquet(split.val, proc / "val.parquet")
    write_parquet(split.test, proc / "test.parquet")

    log(f"Saved splits to {proc} (train/val/test).")

def cmd_train_ctgan(cfg: dict) -> None:
    proc = Path(cfg["data"]["processed_dir"])
    df_train = read_parquet(proc / "train.parquet")

    # Discrete columns = categorical + context cols + label (for label conditioning)
    label = cfg["data"]["label_col"]
    time_col = cfg["data"]["time_col"]
    drop_cols = cfg["features"]["drop_cols"]
    spec = infer_feature_spec(df_train, label_col=label, time_col=time_col, drop_cols=drop_cols)

    discrete = list(spec.categorical_cols) + list(cfg["ctgan"]["condition_cols"]) + [label]
    discrete = [c for c in discrete if c in df_train.columns]

    model_path = cfg["ctgan"]["model_path"]
    train_ctgan(
        df_train=df_train,
        discrete_cols=discrete,
        model_path=model_path,
        epochs=int(cfg["ctgan"]["epochs"]),
        batch_size=int(cfg["ctgan"]["batch_size"]),
        embedding_dim=int(cfg["ctgan"]["embedding_dim"]),
        generator_dim=list(cfg["ctgan"]["generator_dim"]),
        discriminator_dim=list(cfg["ctgan"]["discriminator_dim"]),
        verbose=bool(cfg["ctgan"]["verbose"]),
    )
    log(f"Saved CTGAN model to {model_path}")

def cmd_augment(cfg: dict) -> None:
    proc = Path(cfg["data"]["processed_dir"])
    synth_dir = ensure_dir(cfg["data"]["synth_dir"])
    df_train = read_parquet(proc / "train.parquet")

    label = cfg["data"]["label_col"]
    amount_col = cfg["data"]["amount_col"]
    time_col = cfg["data"]["time_col"]
    group_col = cfg["data"]["group_col_for_sequences"]
    condition_cols = list(cfg["ctgan"]["condition_cols"])

    # Build categorical keep-sets from training to reduce OOV rate
    cat_keep = {}
    for c in cfg["data"]["id_cols_for_entities"]:
        if c in df_train.columns:
            vc = df_train[c].astype("object").fillna("NA").value_counts()
            keep = set(vc.index.tolist())
            cat_keep[c] = keep

    # How many fraud to generate?
    n_fraud = int((df_train[label] == 1).sum())
    mult = float(cfg["augmentation"]["target_fraud_multiplier"])
    n_gen = max(1, int(n_fraud * max(0.0, mult - 1.0)))

    vcfg = ValidityConfig(**cfg["augmentation"]["validity"])
    mcfg = MotifConfig(
        key_pairs=[tuple(x) for x in cfg["augmentation"]["motif"]["key_pairs"]],
        min_pair_count=int(cfg["augmentation"]["motif"]["min_pair_count"]),
    )
    acfg = AssignConfig(**cfg["augmentation"]["assign"])

    gen = generate_filtered_assigned_fraud(
        model_path=cfg["ctgan"]["model_path"],
        train_df=df_train,
        n_samples=n_gen,
        label_col=label,
        condition_cols=condition_cols,
        amount_col=amount_col,
        group_col=group_col,
        time_col=time_col,
        cat_keep=cat_keep,
        vcfg=vcfg,
        mcfg=mcfg,
        acfg=acfg,
        seed=int(cfg["run"]["seed"]),
    )

    out_path = Path(synth_dir) / "synthetic_fraud.parquet"
    write_parquet(gen, out_path)
    log(f"Generated {len(gen)} synthetic fraud rows -> {out_path}")

def cmd_train(cfg: dict) -> None:
    # Two-stage path:
    # 1) Fit feature transforms on train
    # 2) (Optional) augment train with synthetic fraud
    # 3) Build sequences over transformed features
    # 4) Train TCN
    proc = Path(cfg["data"]["processed_dir"])
    synth_dir = Path(cfg["data"]["synth_dir"])

    df_train = read_parquet(proc / "train.parquet")
    df_val = read_parquet(proc / "val.parquet")
    df_test = read_parquet(proc / "test.parquet")

    label = cfg["data"]["label_col"]
    time_col = cfg["data"]["time_col"]
    tx_id_col = "TransactionID"
    drop_cols = cfg["features"]["drop_cols"]

    # Augment training if enabled and file exists
    synth_file = synth_dir / "synthetic_fraud.parquet"
    if cfg["augmentation"]["enabled"] and synth_file.exists():
        syn = read_parquet(synth_file)
        # keep common columns
        common = [c for c in df_train.columns if c in syn.columns]
        syn = syn[common].copy()
        df_train_aug = pd.concat([df_train[common], syn], axis=0, ignore_index=True)
        log(f"Augmented train: {len(df_train)} -> {len(df_train_aug)} rows (added {len(syn)}).")
    else:
        df_train_aug = df_train

    spec = infer_feature_spec(df_train_aug, label_col=label, time_col=time_col, drop_cols=drop_cols)
    Xtr, Xva, Xte, meta = fit_transform_features(
        train=df_train_aug,
        val=df_val,
        test=df_test,
        spec=spec,
        categorical_min_freq=int(cfg["features"]["categorical_min_freq"]),
        one_hot=bool(cfg["features"]["one_hot_categoricals"]),
        scaler_type=str(cfg["features"]["numeric_scaler"]),
    )

    ytr = df_train_aug[label].astype("int64").values
    yva = df_val[label].astype("int64").values
    yte = df_test[label].astype("int64").values

    # Sequence building (default per card1)
    group_col = cfg["data"]["group_col_for_sequences"]
    seq_cfg = cfg["sequence"]
    tr_seq = build_sequences(df_train_aug.assign(TransactionID=np.arange(len(df_train_aug))),
                             X=Xtr["X"], y=ytr, group_col=group_col, time_col=time_col, tx_id_col="TransactionID",
                             window=int(seq_cfg["window"]), stride=int(seq_cfg["stride"]), min_len=int(seq_cfg["min_len"]))
    va_seq = build_sequences(df_val.assign(TransactionID=np.arange(len(df_val))),
                             X=Xva["X"], y=yva, group_col=group_col, time_col=time_col, tx_id_col="TransactionID",
                             window=int(seq_cfg["window"]), stride=int(seq_cfg["stride"]), min_len=int(seq_cfg["min_len"]))
    te_seq = build_sequences(df_test.assign(TransactionID=np.arange(len(df_test))),
                             X=Xte["X"], y=yte, group_col=group_col, time_col=time_col, tx_id_col="TransactionID",
                             window=int(seq_cfg["window"]), stride=int(seq_cfg["stride"]), min_len=int(seq_cfg["min_len"]))

    # Run output dir
    run_dir = ensure_dir(Path(cfg["run"]["output_dir"]) / cfg["run"]["run_name"])
    save_json(run_dir / "feature_meta.json", meta)

    device = cfg["train"]["device"]
    tcn_cfg = TCNConfig(**cfg["model"]["tcn"])
    head_cfg = HeadConfig(**cfg["model"]["head"])
    tr_cfg = TrainConfig(**cfg["train"]["tcn"])

    best_path = train_tcn(
        X_train_seq=tr_seq.X_seq, y_train=tr_seq.y,
        X_val_seq=va_seq.X_seq, y_val=va_seq.y,
        out_dir=run_dir,
        device=device,
        tcn_cfg=tcn_cfg,
        head_cfg=head_cfg,
        train_cfg=tr_cfg,
        fpr_points=list(cfg["eval"]["fpr_points"]),
        cal_bins=int(cfg["eval"]["calibration_bins"]),
        seed=int(cfg["run"]["seed"]),
    )
    log(f"Saved best TCN checkpoint -> {best_path}")

    # Evaluate on test quickly (load best)
    import torch
    from src.models.combined import TCNClassifier, CombinedConfig
    ckpt = torch.load(best_path, map_location=device)
    model = TCNClassifier(in_dim=tr_seq.X_seq.shape[-1], cfg=CombinedConfig(tcn=tcn_cfg, head=head_cfg)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    def _infer(Xseq):
        with torch.no_grad():
            xb = torch.from_numpy(Xseq).to(device)
            logits = model(xb).detach().cpu().numpy()
        return logits

    logits = _infer(te_seq.X_seq)
    res = compute_metrics(te_seq.y, logits, fpr_points=list(cfg["eval"]["fpr_points"]), n_bins=int(cfg["eval"]["calibration_bins"]))
    save_json(run_dir / "test_metrics.json", {
        "test": {
            "auprc": res.auprc,
            "auroc": res.auroc,
            "ece": res.ece,
            "brier": res.brier,
            "recall_at_fpr": res.recall_at_fpr,
        }
    })
    log(f"[TEST] AUPRC={res.auprc:.4f} AUROC={res.auroc:.4f} ECE={res.ece:.4f} Brier={res.brier:.4f}")

def cmd_eval(cfg: dict) -> None:
    # Basic eval is already run in cmd_train; this is a placeholder for richer eval.
    log("Evaluation is produced during `train` (test_metrics.json). Extend `cmd_eval` for per-slice reports.")

def cmd_stress(cfg: dict) -> None:
    # Stress test on test sequences using feature perturbations.
    import torch
    from src.models.combined import TCNClassifier, CombinedConfig
    from src.models.tcn import TCNConfig
    from src.models.head import HeadConfig
    proc = Path(cfg["data"]["processed_dir"])
    df_test = read_parquet(proc / "test.parquet")

    label = cfg["data"]["label_col"]
    time_col = cfg["data"]["time_col"]
    drop_cols = cfg["features"]["drop_cols"]
    group_col = cfg["data"]["group_col_for_sequences"]

    # Fit transforms on train to avoid leakage; load train+val for that purpose
    df_train = read_parquet(Path(cfg["data"]["processed_dir"]) / "train.parquet")
    df_val = read_parquet(Path(cfg["data"]["processed_dir"]) / "val.parquet")

    spec = infer_feature_spec(df_train, label_col=label, time_col=time_col, drop_cols=drop_cols)
    Xtr, Xva, Xte, meta = fit_transform_features(
        train=df_train,
        val=df_val,
        test=df_test,
        spec=spec,
        categorical_min_freq=int(cfg["features"]["categorical_min_freq"]),
        one_hot=bool(cfg["features"]["one_hot_categoricals"]),
        scaler_type=str(cfg["features"]["numeric_scaler"]),
    )

    yte = df_test[label].astype("int64").values
    seq_cfg = cfg["sequence"]
    te_seq = build_sequences(df_test.assign(TransactionID=np.arange(len(df_test))),
                             X=Xte["X"], y=yte, group_col=group_col, time_col=time_col, tx_id_col="TransactionID",
                             window=int(seq_cfg["window"]), stride=int(seq_cfg["stride"]), min_len=int(seq_cfg["min_len"]))

    run_dir = Path(cfg["run"]["output_dir"]) / cfg["run"]["run_name"]
    best_path = run_dir / "tcn_best.pt"
    if not best_path.exists():
        raise FileNotFoundError("No trained model found. Run `python main.py train ...` first.")

    device = cfg["train"]["device"]
    tcn_cfg = TCNConfig(**cfg["model"]["tcn"])
    head_cfg = HeadConfig(**cfg["model"]["head"])
    ckpt = torch.load(best_path, map_location=device)
    model = TCNClassifier(in_dim=te_seq.X_seq.shape[-1], cfg=CombinedConfig(tcn=tcn_cfg, head=head_cfg)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    def infer(Xseq):
        with torch.no_grad():
            xb = torch.from_numpy(Xseq).to(device)
            return model(xb).detach().cpu().numpy()

    base_logits = infer(te_seq.X_seq)
    base = compute_metrics(te_seq.y, base_logits, fpr_points=list(cfg["eval"]["fpr_points"]), n_bins=int(cfg["eval"]["calibration_bins"]))

    X_mask = te_seq.X_seq.copy()
    X_mask = feature_mask(X_mask, p=0.10, seed=int(cfg["run"]["seed"]))
    mask = compute_metrics(te_seq.y, infer(X_mask), fpr_points=list(cfg["eval"]["fpr_points"]), n_bins=int(cfg["eval"]["calibration_bins"]))

    X_noise = additive_noise(te_seq.X_seq, std=0.05, seed=int(cfg["run"]["seed"]))
    noise = compute_metrics(te_seq.y, infer(X_noise), fpr_points=list(cfg["eval"]["fpr_points"]), n_bins=int(cfg["eval"]["calibration_bins"]))

    out = {
        "base": {"auprc": base.auprc, "auroc": base.auroc, "ece": base.ece, "brier": base.brier, "recall_at_fpr": base.recall_at_fpr},
        "mask": {"auprc": mask.auprc, "auroc": mask.auroc, "ece": mask.ece, "brier": mask.brier, "recall_at_fpr": mask.recall_at_fpr},
        "noise": {"auprc": noise.auprc, "auroc": noise.auroc, "ece": noise.ece, "brier": noise.brier, "recall_at_fpr": noise.recall_at_fpr},
    }
    save_json(run_dir / "stress_metrics.json", out)
    log("Saved stress test metrics -> stress_metrics.json")

def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preprocess")
    sub.add_parser("train-ctgan")
    sub.add_parser("augment")
    sub.add_parser("train")
    sub.add_parser("eval")
    sub.add_parser("stress")
    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg["run"]["seed"]))

    if args.cmd == "preprocess":
        cmd_preprocess(cfg)
    elif args.cmd == "train-ctgan":
        cmd_train_ctgan(cfg)
    elif args.cmd == "augment":
        cmd_augment(cfg)
    elif args.cmd == "train":
        cmd_train(cfg)
    elif args.cmd == "eval":
        cmd_eval(cfg)
    elif args.cmd == "stress":
        cmd_stress(cfg)
    else:
        raise ValueError(f"Unknown cmd: {args.cmd}")

if __name__ == "__main__":
    main()
