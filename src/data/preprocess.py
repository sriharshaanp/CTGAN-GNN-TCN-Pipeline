from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

@dataclass
class FeatureSpec:
    numeric_cols: List[str]
    categorical_cols: List[str]
    drop_cols: List[str]

def _make_context_cols(df: pd.DataFrame, time_col: str, amt_col: str, devtype_col: str | None = None) -> pd.DataFrame:
    # Context used for conditional CTGAN (simple, interpretable bins)
    out = df.copy()
    if time_col in out.columns:
        # TransactionDT is seconds from a reference point; approximate hour/day-of-week deterministically
        seconds = out[time_col].astype("float64").fillna(0.0)
        out["ctx_hour"] = ((seconds // 3600) % 24).astype("int16")
        out["ctx_dow"] = ((seconds // 86400) % 7).astype("int8")
    if amt_col in out.columns:
        amt = out[amt_col].astype("float64").fillna(0.0)
        # quantile bins (10 bins)
        qs = np.quantile(amt, np.linspace(0, 1, 11))
        # handle duplicates in quantiles
        qs = np.unique(qs)
        if len(qs) < 3:
            out["ctx_amt_bin"] = 0
        else:
            out["ctx_amt_bin"] = np.digitize(amt, qs[1:-1], right=True).astype("int8")
    if devtype_col and devtype_col in out.columns:
        out["ctx_devtype"] = out[devtype_col].astype("object").fillna("UNK")
    else:
        out["ctx_devtype"] = "UNK"
    return out

def infer_feature_spec(df: pd.DataFrame, label_col: str, time_col: str, drop_cols: List[str]) -> FeatureSpec:
    cols = [c for c in df.columns if c not in set(drop_cols + [label_col])]
    numeric, cat = [], []
    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric.append(c)
        else:
            cat.append(c)
    # keep time_col numeric if present
    if time_col in df.columns and time_col not in numeric:
        numeric.append(time_col)
        if time_col in cat:
            cat.remove(time_col)
    return FeatureSpec(numeric_cols=numeric, categorical_cols=cat, drop_cols=drop_cols)

def fit_transform_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    spec: FeatureSpec,
    categorical_min_freq: int = 50,
    one_hot: bool = False,
    scaler_type: str = "robust",
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict]:
    # Build categorical vocab on train only (leakage-safe)
    cat_maps = {}
    for c in spec.categorical_cols:
        vc = train[c].astype("object").fillna("NA").value_counts()
        keep = set(vc[vc >= categorical_min_freq].index.tolist())
        # OOV bucket
        cat_maps[c] = {"keep": keep}

    def _proc_cat(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in spec.categorical_cols:
            keep = cat_maps[c]["keep"]
            out[c] = out[c].astype("object").fillna("NA").where(out[c].isin(keep), other="__OOV__")
        return out

    train_c = _proc_cat(train)
    val_c = _proc_cat(val)
    test_c = _proc_cat(test)

    # Numeric scaling
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    Xn_train = train_c[spec.numeric_cols].astype("float32").replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    Xn_val = val_c[spec.numeric_cols].astype("float32").replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    Xn_test = test_c[spec.numeric_cols].astype("float32").replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    scaler.fit(Xn_train)
    Xn_train = scaler.transform(Xn_train)
    Xn_val = scaler.transform(Xn_val)
    Xn_test = scaler.transform(Xn_test)

    # Missing indicators for numeric
    miss_train = train_c[spec.numeric_cols].isna().astype("float32").values
    miss_val = val_c[spec.numeric_cols].isna().astype("float32").values
    miss_test = test_c[spec.numeric_cols].isna().astype("float32").values

    Xn_train = np.concatenate([Xn_train, miss_train], axis=1)
    Xn_val = np.concatenate([Xn_val, miss_val], axis=1)
    Xn_test = np.concatenate([Xn_test, miss_test], axis=1)

    # Categorical encoding
    if one_hot:
        # One-hot via pandas (train categories define columns)
        train_oh = pd.get_dummies(train_c[spec.categorical_cols], dummy_na=False)
        val_oh = pd.get_dummies(val_c[spec.categorical_cols], dummy_na=False)
        test_oh = pd.get_dummies(test_c[spec.categorical_cols], dummy_na=False)
        val_oh = val_oh.reindex(columns=train_oh.columns, fill_value=0)
        test_oh = test_oh.reindex(columns=train_oh.columns, fill_value=0)
        Xc_train = train_oh.values.astype("float32")
        Xc_val = val_oh.values.astype("float32")
        Xc_test = test_oh.values.astype("float32")
        cat_meta = {"one_hot_cols": train_oh.columns.tolist()}
    else:
        # Frequency encoding
        enc_maps = {}
        for c in spec.categorical_cols:
            freq = train_c[c].value_counts(normalize=True)
            enc_maps[c] = freq.to_dict()
        def _freq(df: pd.DataFrame) -> np.ndarray:
            cols = []
            for c in spec.categorical_cols:
                m = enc_maps[c]
                cols.append(df[c].map(m).fillna(m.get("__OOV__", 0.0)).astype("float32").values.reshape(-1, 1))
            return np.concatenate(cols, axis=1) if cols else np.zeros((len(df), 0), dtype="float32")
        Xc_train = _freq(train_c)
        Xc_val = _freq(val_c)
        Xc_test = _freq(test_c)
        cat_meta = {"freq_maps": enc_maps}

    X_train = np.concatenate([Xn_train, Xc_train], axis=1).astype("float32")
    X_val = np.concatenate([Xn_val, Xc_val], axis=1).astype("float32")
    X_test = np.concatenate([Xn_test, Xc_test], axis=1).astype("float32")

    meta = {
        "numeric_cols": spec.numeric_cols,
        "categorical_cols": spec.categorical_cols,
        "drop_cols": spec.drop_cols,
        "scaler_type": scaler_type,
        "cat_maps": {k: {"keep": list(v["keep"])} for k, v in cat_maps.items()},
        "cat_meta": cat_meta,
        "num_dim": Xn_train.shape[1],
        "cat_dim": Xc_train.shape[1],
        "in_dim": X_train.shape[1],
    }
    return (
        {"X": X_train},
        {"X": X_val},
        {"X": X_test},
        meta
    )

def preprocess_full(
    df: pd.DataFrame,
    label_col: str,
    time_col: str,
    amt_col: str,
    devtype_col: str | None,
    drop_cols: list[str],
) -> pd.DataFrame:
    df = df.copy()
    df = _make_context_cols(df, time_col=time_col, amt_col=amt_col, devtype_col=devtype_col)
    # Normalize object columns to string
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].astype("object").fillna("NA")
    return df
