"""
packetsense.py - shared code for the PacketSense intrusion detection project.

The notebook (PacketSense.ipynb), the command-line demo (predict.py) and the
dashboard (app.py) all import from this file, so the loading, cleaning,
baseline and prediction logic is written once and behaves the same everywhere.

Dataset: CIC-IDS2017 "MachineLearningCVE" flow CSVs (*_pcap_ISCX.csv),
Canadian Institute for Cybersecurity, https://www.unb.ca/cic/datasets/ids-2017.html
"""

import glob
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

BENIGN = "BENIGN"
META_COLS = ("Label", "BinaryLabel", "SourceFile")
MODEL_NAMES = ("Baseline", "RuleBased", "DecisionTree", "RandomForest")


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def find_day_files(data_dir="."):
    """Return the CIC-IDS2017 day files in a fixed (sorted) order.

    Sorting matters: the train/test split is based on row positions, so the
    files must always be concatenated in the same order.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*_pcap_ISCX.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(data_dir, "*ISCX*.csv")))
    return files


def load_day_files(files):
    """Read and concatenate the day files with compact dtypes.

    Features are read as float32 to halve memory. Column names are stripped
    (the raw files have leading spaces, e.g. ' Label'). If the files do not
    already contain BinaryLabel / SourceFile, they are created here.
    """
    parts = []
    for f in files:
        header = pd.read_csv(f, nrows=0).columns
        dtypes = {}
        for c in header:
            name = c.strip()
            if name == "BinaryLabel":
                dtypes[c] = "int8"
            elif name not in ("Label", "SourceFile"):
                dtypes[c] = "float32"
        d = pd.read_csv(f, dtype=dtypes, low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        # strip spaces; the raw files contain a broken character in the web
        # attack names ("Web Attack \ufffd Brute Force"), replaced by "-"
        d["Label"] = (d["Label"].astype(str).str.strip()
                      .str.replace("\ufffd", "-", regex=False)
                      .str.replace("\u2013", "-", regex=False))
        if "SourceFile" not in d.columns:
            d["SourceFile"] = os.path.basename(f)
        parts.append(d)
        print(f"  loaded {os.path.basename(f):60s} {len(d):>9,} rows")
    df = pd.concat(parts, ignore_index=True)
    if "BinaryLabel" not in df.columns:
        df["BinaryLabel"] = (df["Label"] != BENIGN).astype("int8")
    return df


def get_feature_cols(df):
    """All columns except the label / metadata columns."""
    return [c for c in df.columns if c not in META_COLS]


# --------------------------------------------------------------------------
# 2. Cleaning
# --------------------------------------------------------------------------
def clean(df, drop_duplicates=True):
    """Remove rows that would break training or leak between train and test.

    - +/-inf (e.g. Flow Bytes/s when the flow duration is 0) -> treated as missing
    - rows with any missing feature value are dropped
    - exact duplicate rows are dropped, so the same flow cannot appear in both
      the training and the test set
    Returns the cleaned frame and a small report of what was removed.
    """
    feats = get_feature_cols(df)
    report = {"rows_before": int(len(df))}

    # column by column, to avoid copying the whole 2.5M-row table at once
    n_inf = 0
    for c in feats:
        col = df[c].to_numpy()
        m = np.isinf(col)
        if m.any():
            n_inf += int(m.sum())
            df[c] = np.where(m, np.nan, col).astype(col.dtype)
    report["inf_values"] = n_inf

    nan_rows = df[feats].isna().any(axis=1)
    report["rows_with_missing_or_inf"] = int(nan_rows.sum())
    df = df.loc[~nan_rows]

    if drop_duplicates:
        dup = df.duplicated(subset=feats + ["Label"])
        report["duplicate_rows"] = int(dup.sum())
        df = df.loc[~dup]
    else:
        report["duplicate_rows"] = 0

    df = df.reset_index(drop=True)
    report["rows_after"] = int(len(df))
    return df, report


# --------------------------------------------------------------------------
# 3. Splitting and saving
# --------------------------------------------------------------------------
def split_once(df, test_size=0.20, seed=42):
    """Single stratified train/test split on the fine-grained attack Label."""
    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=test_size, random_state=seed,
        stratify=df["Label"])
    train = df.iloc[np.sort(idx_tr)].reset_index(drop=True)
    test = df.iloc[np.sort(idx_te)].reset_index(drop=True)
    return train, test


def _has_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_table(df, path_stem):
    """Save as Parquet (fast, small) if pyarrow is available, else CSV."""
    if _has_parquet():
        path = path_stem + ".parquet"
        df.to_parquet(path, index=False)
    else:
        path = path_stem + ".csv"
        df.to_csv(path, index=False)
    return path


def load_table(path_stem):
    """Load a table saved by save_table (Parquet preferred, CSV fallback)."""
    if os.path.exists(path_stem + ".parquet") and _has_parquet():
        return pd.read_parquet(path_stem + ".parquet")
    if os.path.exists(path_stem + ".csv"):
        df = pd.read_csv(path_stem + ".csv", low_memory=False)
        feats = get_feature_cols(df)
        df[feats] = df[feats].astype("float32")
        return df
    raise FileNotFoundError(f"No saved table at {path_stem}.parquet or .csv - run Step 1 first.")


# --------------------------------------------------------------------------
# 4. Rule-based (non-AI) baseline
# --------------------------------------------------------------------------
DEFAULT_RULE_FEATURES = ("Flow Packets/s", "Flow Bytes/s", "Total Fwd Packets")


class RuleBasedDetector(BaseEstimator, ClassifierMixin):
    """Classic threshold-style IDS rule, used as a non-AI comparison.

    For each chosen traffic-volume feature we take the given quantile of
    *benign* training traffic as the "normal" limit. A flow is flagged as an
    attack if it exceeds the limit on any of those features. This is how a
    simple hand-tuned rate alarm works; there is no learning of patterns.
    """

    def __init__(self, features=DEFAULT_RULE_FEATURES, quantile=0.99):
        self.features = features
        self.quantile = quantile

    def fit(self, X, y):
        y = np.asarray(y)
        self.features_ = [f for f in self.features if f in X.columns]
        if not self.features_:
            raise ValueError(f"None of the rule features {self.features} are in the data.")
        benign = X.loc[y == 0, self.features_]
        self.thresholds_ = benign.quantile(self.quantile).to_dict()
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        flagged = np.zeros(len(X), dtype=bool)
        for f, t in self.thresholds_.items():
            flagged |= X[f].to_numpy() > t
        return flagged.astype(int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


# --------------------------------------------------------------------------
# 5. Metrics
# --------------------------------------------------------------------------
def evaluate_binary(y_true, y_pred):
    """Binary metrics with attack = positive class (1)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    benign_total = tn + fp
    fpr = fp / benign_total if benign_total else 0.0
    return {
        "Precision": float(precision), "Recall": float(recall), "F1-Score": float(f1),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "FPR": float(fpr),
        "FP per 1000 Benign": float(fpr * 1000),   # false alarms per 1,000 benign flows
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def per_attack_recall(labels, y_pred, min_flows=30):
    """Detection rate for each attack type.

    Works on positions (numpy arrays), never on index labels, so it is safe
    for any sampled or re-indexed test frame.
    """
    labels = np.asarray(labels)
    y_pred = np.asarray(y_pred)
    rows = []
    for lab in sorted(set(labels) - {BENIGN}):
        mask = labels == lab
        n = int(mask.sum())
        detected = int((y_pred[mask] == 1).sum())
        rows.append({"Attack": lab, "Flows": n, "Detected": detected,
                     "Missed": n - detected, "Recall": detected / n if n else 0.0,
                     "Trust": "reliable" if n >= min_flows else "too few to trust"})
    return pd.DataFrame(rows).set_index("Attack")


# --------------------------------------------------------------------------
# 6. Prediction helpers (used by predict.py and app.py)
# --------------------------------------------------------------------------
def load_features(models_dir):
    with open(os.path.join(models_dir, "features.json")) as f:
        return json.load(f)


def load_model(models_dir, name):
    return joblib.load(os.path.join(models_dir, f"{name}.joblib"))


def prepare_input(df, feature_cols):
    """Make an arbitrary flow table ready for the model.

    Strips column names, checks every feature is present, and replaces
    inf / missing values with 0 so a single bad value cannot crash a demo.
    Returns (X, number_of_rows_that_needed_fixing).
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing {len(missing)} feature column(s), e.g. {missing[:5]}")
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    X = X.replace([np.inf, -np.inf], np.nan)
    bad_rows = int(X.isna().any(axis=1).sum())
    X = X.fillna(0.0).astype("float32")
    return X, bad_rows


def predict_flows(model, df, feature_cols):
    """Classify each flow. Returns a results table (one row per flow)."""
    X, bad_rows = prepare_input(df, feature_cols)
    pred = model.predict(X)
    out = pd.DataFrame({"Prediction": np.where(pred == 1, "ATTACK", "BENIGN")})
    if hasattr(model, "predict_proba"):
        out["Attack probability"] = np.round(model.predict_proba(X)[:, 1], 3)
    cols = [str(c).strip() for c in df.columns]
    if "Label" in cols:
        true = df.iloc[:, cols.index("Label")].astype(str).str.strip().to_numpy()
        out["True label"] = true
        out["Correct"] = (pred == 1) == (true != BENIGN)
    if "Destination Port" in feature_cols:
        out.insert(0, "Destination Port", X["Destination Port"].astype(int).to_numpy())
    out.insert(0, "Flow #", np.arange(1, len(out) + 1))
    return out, bad_rows


def make_demo_sample(test_df, n_benign=60, per_attack=8, seed=7):
    """Small, readable sample of real test flows for the live demo:
    some benign traffic plus a few flows of every attack type."""
    rng = np.random.RandomState(seed)
    pieces = []
    for lab, grp in test_df.groupby("Label"):
        k = n_benign if lab == BENIGN else per_attack
        k = min(k, len(grp))
        pieces.append(grp.iloc[rng.choice(len(grp), size=k, replace=False)])
    sample = pd.concat(pieces)
    return sample.sample(frac=1, random_state=seed).reset_index(drop=True)
