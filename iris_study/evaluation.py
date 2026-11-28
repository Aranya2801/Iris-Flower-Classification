import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold)


def fit_maybe_tuned(est, grid, X, y, seed=0, inner_splits=5):
    if not grid:
        return clone(est).fit(X, y), {}
    inner = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
    gs = GridSearchCV(clone(est), grid, cv=inner, scoring="accuracy")
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_


def nested_cv(est, grid, X, y, n_splits=10, n_repeats=5, seed=42):
    """Repeated stratified k-fold on the outside, grid search on the inside.

    Returns (fold_scores, oof) where oof[r, i] is the prediction for sample i
    in repeat r. Every model gets the exact same outer splits for a given
    seed, so the fold scores are paired across models.
    """
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                    random_state=seed)
    rows = []
    oof = np.full((n_repeats, len(y)), -1)
    for k, (tr, te) in enumerate(outer.split(X, y)):
        rep = k // n_splits
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model, params = fit_maybe_tuned(est, grid, X[tr], y[tr], seed=k)
        pred = model.predict(X[te])
        proba = np.clip(model.predict_proba(X[te]), 1e-6, 1)
        proba /= proba.sum(axis=1, keepdims=True)
        oof[rep, te] = pred
        rows.append({
            "fold": k,
            "repeat": rep,
            "accuracy": accuracy_score(y[te], pred),
            "macro_f1": f1_score(y[te], pred, average="macro"),
            "log_loss": log_loss(y[te], proba, labels=[0, 1, 2]),
            "params": str(params),
        })
    return pd.DataFrame(rows), oof


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test.

    The ordinary paired t-test on CV folds is way too optimistic because the
    training sets overlap. The fix inflates the variance by n_test/n_train.
    Returns (mean difference, t, two-sided p).
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p


def summarise(fold_df):
    g = fold_df.groupby("model")
    out = pd.DataFrame({
        "acc_mean": g.accuracy.mean(),
        "acc_std": g.accuracy.std(),
        "macro_f1": g.macro_f1.mean(),
        "log_loss": g.log_loss.mean(),
    })
    return out.sort_values(["acc_mean", "log_loss"], ascending=[False, True])
