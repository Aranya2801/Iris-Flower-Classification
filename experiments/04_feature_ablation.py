"""Which measurements actually matter, and do the engineered ratio
features from v1 help? Hyperparameters are fixed here (no inner search)
so differences come from the features, not from tuning luck."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iris_study.data import FEATURE_SETS, add_ratio_features, get_xy, load_iris
from iris_study.evaluation import corrected_ttest
from iris_study.plotting import RESULTS_DIR, save

df = add_ratio_features(load_iris())
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=7)

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=5000)),
    "LDA": LinearDiscriminantAnalysis(),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=0),
}

scores = {}
for fs_name, cols in FEATURE_SETS.items():
    X, y = get_xy(df, cols)
    for m_name, m in models.items():
        scores[(fs_name, m_name)] = cross_val_score(m, X, y, cv=cv)

rows = []
for (fs, m), s in scores.items():
    _, _, p = corrected_ttest(s, scores[("all 4 raw", m)], n_train=135, n_test=15)
    rows.append({"features": fs, "model": m, "acc_mean": s.mean(),
                 "acc_std": s.std(), "p_vs_raw4": p})
res = pd.DataFrame(rows)
res.to_csv(RESULTS_DIR / "feature_ablation.csv", index=False)
table = res.pivot(index="features", columns="model", values="acc_mean")
table = table.loc[list(FEATURE_SETS)]
print(table.round(4).to_string())
print("\ncorrected t-test p-values vs. 'all 4 raw':")
print(res.pivot(index="features", columns="model", values="p_vs_raw4")
      .loc[list(FEATURE_SETS)].round(3).to_string())

fig, ax = plt.subplots(figsize=(8, 4))
w = 0.26
x = np.arange(len(table))
for i, m in enumerate(models):
    ax.bar(x + (i - 1) * w, table[m], w, label=m)
ax.set_xticks(x, table.index, rotation=25, ha="right")
ax.set_ylim(0.6, 1.06)
ax.set_ylabel("10x10-fold CV accuracy")
ax.set_title("Feature ablation")
ax.legend(ncol=3, loc="upper center", frameon=False)
save(fig, "04_feature_ablation.png")
