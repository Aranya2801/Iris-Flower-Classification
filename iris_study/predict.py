"""Train the final model and predict species with a conformal prediction set.

    python -m iris_study.predict --train
    python -m iris_study.predict 6.3 2.8 5.1 1.5
    python -m iris_study.predict 6.3 2.8 5.1 1.5 --alpha 0.05

The final model is LDA. It came out on top in the nested CV benchmark,
it has no hyperparameters to tune, and it's tiny. Part of the data is
held out to calibrate the conformal sets, so the model saved here is
trained on 105 of the 150 flowers rather than all of them.
"""
import argparse

import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split

from .conformal import SplitConformal
from .data import FEATURES, ROOT, SPECIES, get_xy

MODEL_PATH = ROOT / "models" / "lda_conformal.joblib"


def train(alpha=0.1, seed=0, path=MODEL_PATH):
    X, y = get_xy()
    Xtr, Xcal, ytr, ycal = train_test_split(X, y, test_size=45, stratify=y,
                                            random_state=seed)
    cp = SplitConformal(LinearDiscriminantAnalysis(), alpha=alpha)
    cp.fit(Xtr, ytr, Xcal, ycal)
    # keep the calibration scores so alpha can be changed at predict time
    proba = cp.model_.predict_proba(Xcal)
    bundle = {"model": cp.model_, "cal_scores": 1 - proba[np.arange(len(ycal)), ycal],
              "features": FEATURES, "species": SPECIES}
    path.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load(path=MODEL_PATH):
    if not path.exists():
        return train(path=path)
    return joblib.load(path)


def predict(measurements, alpha=0.1, bundle=None):
    """measurements: (sepal_length, sepal_width, petal_length, petal_width) in cm,
    or an (n, 4) array. Returns a list of dicts."""
    bundle = bundle or load()
    X = np.atleast_2d(np.asarray(measurements, dtype=float))
    if X.shape[1] != 4:
        raise ValueError("expected 4 measurements per flower")
    if (X <= 0).any():
        raise ValueError("measurements must be positive (cm)")

    scores = bundle["cal_scores"]
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    qhat = np.quantile(scores, level, method="higher")

    proba = bundle["model"].predict_proba(X)
    out = []
    for p in proba:
        in_set = [s for s, pi in zip(SPECIES, p) if 1 - pi <= qhat]
        out.append({
            "species": SPECIES[int(p.argmax())],
            "probabilities": dict(zip(SPECIES, p.round(4).tolist())),
            "prediction_set": in_set,
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("values", nargs="*", type=float,
                    help="sepal_length sepal_width petal_length petal_width (cm)")
    ap.add_argument("--alpha", type=float, default=0.1,
                    help="miscoverage level for the prediction set (default 0.1)")
    ap.add_argument("--train", action="store_true", help="(re)train and save the model")
    args = ap.parse_args()

    if args.train:
        train()
        print(f"saved model to {MODEL_PATH.relative_to(ROOT)}")
    if not args.values:
        if not args.train:
            ap.print_usage()
        return
    if len(args.values) != 4:
        ap.error("need exactly 4 measurements")

    r = predict(args.values, alpha=args.alpha)[0]
    print(f"predicted: {r['species']}")
    for s, p in r["probabilities"].items():
        print(f"  {s:11s} {p:6.3f}")
    print(f"{1 - args.alpha:.0%} prediction set: {{{', '.join(r['prediction_set'])}}}")
    if len(r["prediction_set"]) > 1:
        print("(more than one species is plausible for this flower)")


if __name__ == "__main__":
    main()
