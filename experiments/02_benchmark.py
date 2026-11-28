"""Main comparison: 10 classifiers, 5x repeated 10-fold nested CV.

Takes a few minutes on a laptop (the random forest and gradient boosting
grids are most of it). Use --quick to do 1 repeat while debugging.
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from iris_study.data import SPECIES, get_xy, load_iris
from iris_study.evaluation import corrected_ttest, nested_cv, summarise
from iris_study.models import get_models
from iris_study.plotting import RESULTS_DIR, save

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
n_repeats = 1 if args.quick else 5
# --quick is a smoke test (CI uses it); don't let it overwrite the real results
suffix = "_quick" if args.quick else ""
n_splits = 10

df = load_iris()
X, y = get_xy(df)
models = get_models()

all_folds, oofs = [], {}
for name, (est, grid) in models.items():
    t0 = time.time()
    folds, oof = nested_cv(est, grid, X, y, n_splits=n_splits, n_repeats=n_repeats)
    folds["model"] = name
    all_folds.append(folds)
    oofs[name] = oof
    print(f"{name:13s} acc={folds.accuracy.mean():.4f} +/- {folds.accuracy.std():.4f}"
          f"  ({time.time() - t0:.0f}s)")

folds = pd.concat(all_folds, ignore_index=True)
RESULTS_DIR.mkdir(exist_ok=True)
folds.to_csv(RESULTS_DIR / f"benchmark_folds{suffix}.csv", index=False)

summary = summarise(folds)

# --- significance vs the best model ------------------------------------
n_test = len(y) / n_splits
n_train = len(y) - n_test
best = summary.index[0]
acc = folds.pivot(index="fold", columns="model", values="accuracy")
pvals = {}
for m in summary.index:
    if m == best:
        pvals[m] = np.nan
        continue
    _, _, p = corrected_ttest(acc[best], acc[m], n_train, n_test)
    pvals[m] = p
summary["p_vs_best"] = pd.Series(pvals)
summary.to_csv(RESULTS_DIR / f"benchmark_summary{suffix}.csv")
print("\n", summary.round(4).to_string())

fried = stats.friedmanchisquare(*[acc[m] for m in acc.columns])
print(f"\nFriedman test over {len(acc)} folds: chi2={fried.statistic:.2f}, p={fried.pvalue:.3g}")
print("(folds aren't independent, so treat this p-value as a rough guide only)")

# --- which flowers keep getting misclassified? --------------------------
# error rate per sample, averaged over all models and repeats
err = np.mean([(o != y) for o in oofs.values()], axis=(0, 1))
# sample_no is 1-indexed so it matches how the iris literature numbers flowers
hard = (pd.DataFrame({"sample_no": np.arange(1, len(y) + 1), "species": df.species,
                      "error_rate": err})
        .query("error_rate > 0.2").sort_values("error_rate", ascending=False))
hard = hard.join(df.drop(columns="species").set_index(np.arange(1, len(y) + 1)),
                 on="sample_no")
hard.to_csv(RESULTS_DIR / f"hard_samples{suffix}.csv", index=False)
print(f"\n{len(hard)} samples misclassified in >20% of (model, repeat) runs:")
print(hard.to_string(index=False))

# pooled confusion matrix for the best model
from sklearn.metrics import confusion_matrix
cm = sum(confusion_matrix(y, o) for o in oofs[best]) / n_repeats

# --- figures -------------------------------------------------------------
order = summary.index.tolist()
fig, ax = plt.subplots(figsize=(9, 4))
ax.boxplot([acc[m] for m in order], showmeans=True, widths=0.6)
ax.set_xticks(range(1, len(order) + 1), order, rotation=30, ha="right")
ax.set_ylabel("fold accuracy (15 test flowers per fold)")
ax.set_title(f"Nested CV accuracy, {n_repeats}x{n_splits}-fold "
             f"(triangle = mean)")
ax.set_ylim(0.75, 1.02)
save(fig, f"02_benchmark_boxplot{suffix}.png")

fig, ax = plt.subplots(figsize=(4.2, 3.6))
im = ax.imshow(cm, cmap="Blues")
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center",
                color="white" if cm[i, j] > 25 else "black")
ax.set_xticks(range(3), SPECIES)
ax.set_yticks(range(3), SPECIES)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.grid(False)
ax.set_title(f"{best}: out-of-fold confusion\n(mean over repeats)")
save(fig, f"02_confusion_best{suffix}.png")
