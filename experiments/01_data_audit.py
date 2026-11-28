"""Look at the data before modelling anything."""
import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from iris_study.data import FEATURES, SPECIES, audit, load_iris
from iris_study.plotting import COLORS, RESULTS_DIR, save

df = load_iris()
rep = audit(df)
print(json.dumps(rep, indent=2))
RESULTS_DIR.mkdir(exist_ok=True)
with open(RESULTS_DIR / "data_audit.json", "w") as f:
    json.dump(rep, f, indent=2)

# pair plot
g = sns.pairplot(df, vars=FEATURES, hue="species", palette=COLORS,
                 corner=True, plot_kws={"s": 18, "alpha": 0.8}, height=1.9)
g.figure.suptitle("Iris: pairwise feature plots", y=1.01)
save(g.figure, "01_pairplot.png")

# PCA on standardised features
Z = StandardScaler().fit_transform(df[FEATURES])
pca = PCA().fit(Z)
pc = pca.transform(Z)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for s in SPECIES:
    m = (df.species == s).to_numpy()
    axes[0].scatter(pc[m, 0], pc[m, 1], s=18, label=s, color=COLORS[s])
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
axes[0].legend()
axes[0].set_title("PCA projection (standardised)")
axes[1].bar(range(1, 5), pca.explained_variance_ratio_, color="grey")
axes[1].plot(range(1, 5), np.cumsum(pca.explained_variance_ratio_), "ko-")
axes[1].set_xticks(range(1, 5))
axes[1].set_xlabel("component")
axes[1].set_title("explained variance")
save(fig, "01_pca.png")

print("\nper-species means (cm):")
print(df.groupby("species", observed=True)[FEATURES].mean().round(2))
