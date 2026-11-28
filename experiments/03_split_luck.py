"""How much does a single 80/20 split tell you?

v1 of this repo reported 100% test accuracy for logistic regression. That
was one random 30-flower test set. Here I just redo that split 2000 times
with different seeds and look at the spread.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iris_study.data import get_xy
from iris_study.plotting import RESULTS_DIR, save

X, y = get_xy()
N_SPLITS = 2000

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "LDA": LinearDiscriminantAnalysis(),
}

rows = []
for seed in range(N_SPLITS):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=seed)
    for name, m in models.items():
        rows.append({"seed": seed, "model": name,
                     "accuracy": m.fit(Xtr, ytr).score(Xte, yte)})
res = pd.DataFrame(rows)
res.to_csv(RESULTS_DIR / "split_luck.csv", index=False)

for name, g in res.groupby("model"):
    a = g.accuracy
    lo, hi = np.percentile(a, [2.5, 97.5])
    print(f"{name}: mean={a.mean():.4f}  95% of splits in [{lo:.3f}, {hi:.3f}]  "
          f"P(acc=100%)={np.mean(a == 1):.1%}  P(acc<=90%)={np.mean(a <= 0.9):.1%}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
bins = np.arange(0.8, 1.0 + 1 / 30, 1 / 30) - 1 / 60
for ax, (name, g) in zip(axes, res.groupby("model")):
    ax.hist(g.accuracy, bins=bins, color="grey", edgecolor="white",
            weights=np.ones(len(g)) / len(g))
    ax.axvline(g.accuracy.mean(), color="k", ls="--", lw=1,
               label=f"mean {g.accuracy.mean():.3f}")
    ax.set_title(f"{name}, {N_SPLITS} random 80/20 splits")
    ax.set_xlabel("test accuracy (30 flowers)")
    ax.legend(loc="upper left")
axes[0].set_ylabel("fraction of splits")
save(fig, "03_split_luck.png")
