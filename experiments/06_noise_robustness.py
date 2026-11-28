"""What if the measurements are sloppier than Anderson's?

The dataset is recorded to 0.1 cm. Someone measuring flowers with a ruler
in the field will be less precise than that. I train on the clean data and
add Gaussian noise (sd in cm) only to the test flowers, inside 10-fold CV,
repeated 20 times.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from iris_study.data import get_xy
from iris_study.plotting import RESULTS_DIR, save

X, y = get_xy()
NOISE_SD = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
N_REP = 20

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=5000)),
    "LDA": LinearDiscriminantAnalysis(),
    "kNN (k=9)": make_pipeline(StandardScaler(), KNeighborsClassifier(9)),
    "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=10)),
    "DecisionTree": DecisionTreeClassifier(max_depth=3, random_state=0),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=0),
}

rng = np.random.default_rng(11)
rows = []
for rep in range(N_REP):
    cv = StratifiedKFold(10, shuffle=True, random_state=rep)
    for tr, te in cv.split(X, y):
        fitted = {n: m.fit(X[tr], y[tr]) for n, m in models.items()}
        # same noise draw for every model so the comparison is paired
        base_noise = rng.standard_normal((len(te), X.shape[1]))
        for sd in NOISE_SD:
            Xte = np.clip(X[te] + sd * base_noise, 0.05, None)
            for n, m in fitted.items():
                rows.append({"noise_sd": sd, "model": n,
                             "accuracy": m.score(Xte, y[te])})

res = pd.DataFrame(rows)
res.to_csv(RESULTS_DIR / "noise_robustness.csv", index=False)
tab = res.groupby(["noise_sd", "model"]).accuracy.mean().unstack()
print(tab.round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 4))
for n in models:
    ax.plot(tab.index, tab[n], "o-", ms=4, label=n)
ax.set_xlabel("measurement noise added to test flowers, sd (cm)")
ax.set_ylabel("accuracy")
ax.set_title("Robustness to measurement error")
ax.legend()
save(fig, "06_noise_robustness.png")
