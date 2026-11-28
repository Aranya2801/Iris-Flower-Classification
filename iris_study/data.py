from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "iris.csv"

FEATURES = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]
SPECIES = ["setosa", "versicolor", "virginica"]


def load_iris(path=DATA_PATH):
    df = pd.read_csv(path)
    missing = set(FEATURES + ["species"]) - set(df.columns)
    if missing:
        raise ValueError(f"iris csv is missing columns: {sorted(missing)}")
    df["species"] = pd.Categorical(df["species"], categories=SPECIES)
    return df


def add_ratio_features(df):
    """The 4 hand-made features from v1 of this repo. Kept so the ablation
    can check whether they actually help (spoiler: they don't)."""
    out = df.copy()
    out["sepal_area"] = out.sepal_length_cm * out.sepal_width_cm
    out["petal_area"] = out.petal_length_cm * out.petal_width_cm
    out["sepal_petal_ratio"] = out.sepal_length_cm / out.petal_length_cm
    out["petal_aspect_ratio"] = out.petal_length_cm / out.petal_width_cm
    return out


ENGINEERED = ["sepal_area", "petal_area", "sepal_petal_ratio", "petal_aspect_ratio"]

FEATURE_SETS = {
    "all 4 raw": FEATURES,
    "petal only": ["petal_length_cm", "petal_width_cm"],
    "sepal only": ["sepal_length_cm", "sepal_width_cm"],
    "petal width only": ["petal_width_cm"],
    "petal length only": ["petal_length_cm"],
    "raw + engineered": FEATURES + ENGINEERED,
    "engineered only": ENGINEERED,
}


def get_xy(df=None, features=FEATURES):
    if df is None:
        df = load_iris()
    if any(f in ENGINEERED for f in features) and "petal_area" not in df:
        df = add_ratio_features(df)
    X = df[features].to_numpy(dtype=float)
    y = df["species"].cat.codes.to_numpy()
    return X, y


def audit(df):
    """Quick sanity checks I ran before trusting the data."""
    report = {
        "n_rows": len(df),
        "n_missing": int(df.isna().sum().sum()),
        "class_counts": df.species.value_counts().sort_index().to_dict(),
    }
    dup_mask = df.duplicated(keep=False)
    report["duplicate_rows"] = df.index[dup_mask].tolist()

    # Bezdek et al. (1999) pointed out that the UCI copy of iris has two
    # typos vs. Fisher's original paper (samples 35 and 38, 1-indexed).
    # Check which version this file is.
    fisher = {34: [4.9, 3.1, 1.5, 0.2], 37: [4.9, 3.6, 1.4, 0.1]}
    uci = {34: [4.9, 3.1, 1.5, 0.1], 37: [4.9, 3.1, 1.5, 0.1]}
    vals = {i: df.loc[i, FEATURES].tolist() for i in fisher}
    if all(np.allclose(vals[i], fisher[i]) for i in fisher):
        report["version"] = "Fisher (1936) corrected values"
    elif all(np.allclose(vals[i], uci[i]) for i in uci):
        report["version"] = "UCI iris.data (contains the two known typos)"
    else:
        report["version"] = "unknown"
    return report
