"""How many labelled flowers do you actually need?

For each training size n (per species) draw n flowers of each species at
random, train, and test on everything that wasn't drawn. Repeat 300 times.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iris_study.data import get_xy
from iris_study.plotting import RESULTS_DIR, save

X, y = get_xy()
rng = np.random.default_rng(3)
SIZES = [2, 3, 5, 8, 12, 20, 30, 40]
N_REP = 300

models = {
    "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=5000)),
    "LDA": lambda: LinearDiscriminantAnalysis(),
    "GaussianNB": lambda: GaussianNB(),
    # k can't be bigger than the training set at n=2
    "1-NN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, random_state=0),
}

idx_by_class = [np.flatnonzero(y == c) for c in range(3)]
rows = []
for n in SIZES:
    for r in range(N_REP):
        tr = np.concatenate([rng.choice(ix, n, replace=False) for ix in idx_by_class])
        te = np.setdiff1d(np.arange(len(y)), tr)
        for name, make in models.items():
            if name == "LDA" and n < 3:
                continue  # within-class covariance is singular with 2 per class
            acc = make().fit(X[tr], y[tr]).score(X[te], y[te])
            rows.append({"n_per_class": n, "model": name, "accuracy": acc})

res = pd.DataFrame(rows)
res.to_csv(RESULTS_DIR / "learning_curve.csv", index=False)
tab = res.groupby(["n_per_class", "model"]).accuracy.mean().unstack()
print(tab.round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 4))
for name in models:
    g = res[res.model == name].groupby("n_per_class").accuracy
    m, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
    ax.plot(m.index, m, "o-", label=name, ms=4)
    ax.fill_between(m.index, lo, hi, alpha=0.12)
ax.set_xscale("log")
ax.set_xticks(SIZES, SIZES)
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel("training flowers per species (log scale)")
ax.set_ylabel("accuracy on held-out flowers")
ax.set_title("Learning curves (bands: 10th-90th percentile over 300 draws)")
ax.legend()
save(fig, "05_learning_curve.png")
