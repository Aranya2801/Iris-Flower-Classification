"""Split conformal prediction for a probabilistic classifier.

Instead of a single label, return the set of species we can't rule out at
level alpha. If the calibration and test points are exchangeable, the set
contains the true species with probability >= 1 - alpha. Nothing fancy,
it's the standard recipe from Angelopoulos & Bates, "A Gentle Introduction
to Conformal Prediction" (2021), section 1.
"""
import numpy as np
from sklearn.base import clone


class SplitConformal:
    def __init__(self, estimator, alpha=0.1, class_conditional=False):
        self.estimator = estimator
        self.alpha = alpha
        # class_conditional=True is the "Mondrian" version: separate
        # threshold per class, so coverage holds for each species on its own
        self.class_conditional = class_conditional

    def fit(self, X_train, y_train, X_cal, y_cal):
        self.model_ = clone(self.estimator).fit(X_train, y_train)
        proba = self.model_.predict_proba(X_cal)
        scores = 1 - proba[np.arange(len(y_cal)), y_cal]
        self.n_classes_ = proba.shape[1]
        if self.class_conditional:
            self.qhat_ = np.array([
                self._quantile(scores[y_cal == c]) for c in range(self.n_classes_)
            ])
        else:
            self.qhat_ = np.full(self.n_classes_, self._quantile(scores))
        return self

    def _quantile(self, scores):
        n = len(scores)
        if n == 0:
            return 1.0
        level = np.ceil((n + 1) * (1 - self.alpha)) / n
        if level > 1:  # not enough calibration points for this alpha
            return 1.0
        return np.quantile(scores, level, method="higher")

    def predict_set(self, X):
        proba = self.model_.predict_proba(X)
        return (1 - proba) <= self.qhat_[None, :]  # boolean (n, n_classes)


def coverage_and_size(sets, y):
    covered = sets[np.arange(len(y)), y].mean()
    return covered, sets.sum(axis=1).mean()
