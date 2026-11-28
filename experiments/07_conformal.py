"""Conformal prediction sets: honest "I'm not sure" answers.

A versicolor/virginica flower near the boundary shouldn't get a confident
single label. Split conformal gives a set of plausible species with a
coverage guarantee. I check the guarantee empirically over 1000 random
train / calibration / test splits (60 / 45 / 45 flowers).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iris_study.conformal import SplitConformal, coverage_and_size
from iris_study.data import SPECIES, get_xy
from iris_study.plotting import RESULTS_DIR, save

X, y = get_xy()
ALPHAS = [0.2, 0.1, 0.05]
N_SPLITS = 1000
base = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=5000))

rows = []
for seed in range(N_SPLITS):
    Xtr, Xrest, ytr, yrest = train_test_split(X, y, train_size=60, stratify=y,
                                              random_state=seed)
    Xcal, Xte, ycal, yte = train_test_split(Xrest, yrest, test_size=0.5,
                                            stratify=yrest, random_state=seed)
    for mondrian in (False, True):
        for a in ALPHAS:
            cp = SplitConformal(base, alpha=a, class_conditional=mondrian)
            sets = cp.fit(Xtr, ytr, Xcal, ycal).predict_set(Xte)
            cov, size = coverage_and_size(sets, yte)
            r = {"seed": seed, "alpha": a, "mondrian": mondrian,
                 "coverage": cov, "avg_set_size": size,
                 "frac_singleton": np.mean(sets.sum(1) == 1),
                 "frac_empty": np.mean(sets.sum(1) == 0)}
            for c, s in enumerate(SPECIES):
                r[f"cov_{s}"] = sets[yte == c, c].mean()
            rows.append(r)

res = pd.DataFrame(rows)
res.to_csv(RESULTS_DIR / "conformal.csv", index=False)
summary = (res.drop(columns="seed").groupby(["mondrian", "alpha"]).mean()
           .assign(target=lambda d: 1 - d.index.get_level_values("alpha")))
print(summary.round(3).to_string())
# the guarantee is about the average over calibration draws, but it's also
# worth knowing how much a single deployment can be off
print("\nworst 5% of splits, coverage at alpha=0.1 (marginal):",
      res.query("alpha == 0.1 and not mondrian").coverage.quantile(0.05).round(3))

# example: fit once on a fixed split and show the ambiguous flowers
Xtr, Xrest, ytr, yrest = train_test_split(X, y, train_size=60, stratify=y, random_state=0)
Xcal, Xte, ycal, yte = train_test_split(Xrest, yrest, test_size=0.5, stratify=yrest, random_state=0)
cp = SplitConformal(base, alpha=0.05).fit(Xtr, ytr, Xcal, ycal)
sets = cp.predict_set(Xte)
proba = cp.model_.predict_proba(Xte)
amb = np.flatnonzero(sets.sum(1) != 1)
print("\nnon-singleton sets on split seed=0, alpha=0.05:")
for i in amb:
    labels = [SPECIES[c] for c in np.flatnonzero(sets[i])]
    print(f"  x={Xte[i]}  true={SPECIES[yte[i]]:10s}  set={labels}  "
          f"p={np.round(proba[i], 2)}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for mondrian, ls in [(False, "-"), (True, "--")]:
    s = summary.loc[mondrian]
    lab = "class-conditional" if mondrian else "marginal"
    axes[0].plot(1 - s.index, s.coverage, "o" + ls, label=lab)
    axes[1].plot(1 - s.index, s.avg_set_size, "o" + ls, label=lab)
axes[0].plot([0.78, 0.97], [0.78, 0.97], color="grey", lw=1, label="target")
axes[0].set_xlabel("target coverage 1 - alpha")
axes[0].set_ylabel("empirical coverage")
axes[0].legend()
axes[1].annotate("15 calibration flowers per class\nis too few for 95% per class",
                 xy=(0.95, 3.0), xytext=(0.82, 2.3), fontsize=8,
                 arrowprops={"arrowstyle": "->", "color": "grey"})
axes[1].set_xlabel("target coverage 1 - alpha")
axes[1].set_ylabel("average set size (species)")
axes[1].legend()
fig.suptitle(f"Split conformal with logistic regression, {N_SPLITS} random splits")
save(fig, "07_conformal.png")
