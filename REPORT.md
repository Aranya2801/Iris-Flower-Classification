# How well can you actually classify iris flowers?

Aranya Ghosh

## Abstract

Fisher's iris data is usually treated as a solved problem, and many tutorials (including the first version of this repo) report 100% test accuracy. I re-evaluated ten classifiers on it with 5x repeated 10-fold nested cross-validation and a variance-corrected significance test. The best model, plain linear discriminant analysis, reaches 97.9% ± 3.7% accuracy; the gap to most other models is not statistically distinguishable once fold overlap is accounted for. A single 80/20 split, which is what most people report, gives 100% for LDA about half the time and anywhere from 90% to 100% for logistic regression, so a "100%" headline mostly reflects which split you happened to draw. I also looked at which features matter (one petal measurement gets you to 96%), how much labelled data is needed (5 flowers per species gets LDA to 95%), how robust the models are to sloppier measurements, and whether split conformal prediction gives honest uncertainty for the flowers that sit between versicolor and virginica. It does on average, but the per-species picture is worse than the headline coverage suggests unless you calibrate per class.

## 1. Motivation

The first version of this project trained ten models on one 80/20 split and reported a leaderboard with logistic regression and LDA at 100%. That number was real, but it was one draw of 30 test flowers. I wanted to know:

1. What is a defensible accuracy estimate, and are the differences between models real?
2. How much of the "100%" was luck?
3. Do the four engineered ratio features I added actually help?
4. How much data and measurement precision does the problem really need?
5. Can the model say "I don't know" in a calibrated way for the ambiguous flowers?

## 2. Data

150 flowers, 50 per species, four measurements in cm recorded to one decimal (Anderson 1935, published by Fisher 1936). Checks (`experiments/01_data_audit.py`):

- No missing values, classes balanced.
- The file contains Fisher's original values. The widely used UCI copy has two typos in samples 35 and 38 (Bezdek et al., 1999); this one doesn't.
- Samples 102 and 143 are exact duplicates (same four measurements, both virginica). I kept both because removing one changes nothing measurable, but it means a tiny bit of leakage is possible when they land on opposite sides of a split.
- PCA on standardised features: PC1 explains 73.0% and PC1+PC2 95.8% of the variance. Setosa is completely separated; versicolor and virginica overlap.

![pca](figures/01_pca.png)

## 3. Methods

**Models.** Logistic regression, LDA, QDA, Gaussian naive Bayes, kNN, RBF SVM (Platt-scaled for probabilities), decision tree, random forest, gradient boosting and a one-hidden-layer MLP. Scale-sensitive models get a `StandardScaler` inside the pipeline so the scaler is fitted only on training folds. Grids are deliberately small (`iris_study/models.py`).

**Evaluation.** Nested CV: 10-fold stratified outer loop repeated 5 times (50 outer folds, 15 test flowers each), with a 5-fold grid search on each outer training set. All models see the same outer splits, so fold scores are paired. I report accuracy, macro-F1 and log loss.

**Significance.** A plain paired t-test across CV folds is badly anti-conservative because training sets overlap. I use the Nadeau and Bengio (2003) corrected resampled t-test, which inflates the variance by a factor of (1/k + n_test/n_train). A Friedman test across all ten models is reported as well, with the caveat that it also assumes independent blocks.

**Conformal prediction.** Split conformal with nonconformity score 1 - p(true class), as in Angelopoulos and Bates (2021). Both the standard (marginal) version and the class-conditional ("Mondrian") version, which calibrates a separate threshold per species. Evaluated over 1000 random 60/45/45 train/calibration/test splits.

Everything is seeded and reruns in about 8 minutes on a laptop (`make experiments`).

## 4. Results

### 4.1 Model comparison

| model | accuracy | sd over folds | macro-F1 | log loss | p vs LDA |
|---|---|---|---|---|---|
| **LDA** | **0.979** | 0.037 | 0.979 | **0.054** | - |
| QDA | 0.972 | 0.043 | 0.972 | 0.060 | 0.51 |
| LogReg | 0.961 | 0.049 | 0.961 | 0.092 | 0.18 |
| MLP | 0.957 | 0.048 | 0.957 | 0.115 | 0.12 |
| SVM-RBF | 0.956 | 0.053 | 0.956 | 0.170 | 0.16 |
| GaussianNB | 0.955 | 0.049 | 0.954 | 0.132 | 0.17 |
| RandomForest | 0.953 | 0.049 | 0.953 | 0.165 | 0.11 |
| kNN | 0.949 | 0.055 | 0.949 | 0.147 | 0.07 |
| GradBoost | 0.947 | 0.049 | 0.946 | 0.229 | 0.04 |
| DecisionTree | 0.935 | 0.055 | 0.934 | 0.560 | 0.03 |

![benchmark](figures/02_benchmark_boxplot.png)

The Friedman test says the models are not all equal (chi2 = 66.1, p < 1e-10). Pairwise, though, only gradient boosting and the single decision tree come out worse than LDA at p < 0.05, and neither survives a Holm correction for nine comparisons. So the honest summary is: LDA is the best point estimate, it also has by far the best log loss, and the simple parametric models (LDA, QDA, logistic regression) are at least as good as anything more complicated. That fits the data: within each species the measurements look roughly Gaussian with similar covariance, which is exactly LDA's assumption.

A typical outer fold has 0 or 1 errors out of 15, so fold accuracy takes basically three values (1.0, 0.933, 0.867). The boxplots look coarse for that reason.

### 4.2 The 100% problem

I repeated the original setup (stratified 80/20 split, 30 test flowers) with 2000 different seeds.

| model | mean | middle 95% of splits | P(100%) | P(≤ 90%) |
|---|---|---|---|---|
| LDA | 0.979 | 0.933 - 1.000 | 49% | 1% |
| LogReg | 0.956 | 0.900 - 1.000 | 23% | 13% |

![split luck](figures/03_split_luck.png)

One split of 30 flowers can't separate a 96% model from a 100% model. Getting 100% for logistic regression happens about one time in four. The v1 leaderboard ranked models by differences smaller than this noise.

### 4.3 Which features matter

Fixed hyperparameters, 10x10-fold CV:

| features | LogReg | LDA | RandomForest |
|---|---|---|---|
| all 4 raw | 0.972 | 0.979 | 0.953 |
| petal length + width | 0.955 | 0.957 | 0.964 |
| sepal length + width | 0.810 | 0.797 | 0.730 |
| petal width only | 0.960 | 0.960 | 0.955 |
| petal length only | 0.953 | 0.943 | 0.925 |
| raw + 4 engineered | 0.971 | 0.980 | 0.959 |
| 4 engineered only | 0.974 | 0.967 | 0.971 |

![ablation](figures/04_feature_ablation.png)

A single number, petal width, gets 96%. Sepals alone are much worse (~80%) and the drop is the only one that is significant (p < 0.001 for all three models). The engineered area and ratio features don't help: adding them to the raw four changes accuracy by less than 0.01 with p between 0.34 and 0.82. The v1 README said they pushed logistic regression from 96% to 100%; that was a single-split artefact.

### 4.4 How much data do you need?

Training on n random flowers per species and testing on the rest, 300 repetitions per n:

| flowers per species | 2 | 3 | 5 | 8 | 12 | 20 | 40 |
|---|---|---|---|---|---|---|---|
| LDA | - | 0.901 | 0.950 | 0.960 | 0.968 | 0.974 | 0.979 |
| LogReg | 0.837 | 0.879 | 0.921 | 0.941 | 0.950 | 0.962 | 0.968 |
| RandomForest | **0.900** | **0.923** | 0.938 | 0.947 | 0.949 | 0.951 | 0.950 |
| GaussianNB | 0.628 | 0.817 | 0.910 | 0.938 | 0.946 | 0.952 | 0.953 |
| 1-NN | 0.839 | 0.863 | 0.899 | 0.915 | 0.924 | 0.936 | 0.945 |

![learning curve](figures/05_learning_curve.png)

LDA is within 3 points of its final accuracy with only 5 flowers per species. Random forest is the best choice with 2-3 examples per class but plateaus around 95% and is overtaken by LDA from 5 per class on. Naive Bayes is terrible at n=2 because it has to estimate a variance from two points.

### 4.5 Robustness to measurement error

Models trained on clean data, Gaussian noise added to the test flowers only (20 x 10-fold, same noise draw for every model):

| noise sd (cm) | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| LDA | 0.980 | 0.976 | 0.970 | 0.952 | 0.921 | 0.852 |
| LogReg | 0.973 | 0.969 | 0.964 | 0.947 | 0.913 | 0.831 |
| RandomForest | 0.950 | 0.949 | 0.946 | 0.934 | 0.911 | 0.850 |
| SVM-RBF | 0.961 | 0.961 | 0.957 | 0.937 | 0.897 | 0.827 |
| kNN (k=9) | 0.956 | 0.951 | 0.949 | 0.927 | 0.899 | 0.832 |
| DecisionTree | 0.949 | 0.947 | 0.942 | 0.912 | 0.862 | 0.763 |

![noise](figures/06_noise_robustness.png)

Noise on the order of the recording precision (0.05-0.1 cm) costs about a point. The single decision tree degrades fastest because its hard thresholds sit right in the versicolor/virginica overlap; averaging many trees (random forest) fixes most of that and it ends up as robust as LDA at the highest noise level.

### 4.6 The flowers everyone gets wrong

Out-of-fold error rate per flower, averaged over all 10 models and 5 repeats. Nine flowers are misclassified more than 20% of the time, all versicolor or virginica:

| sample | true species | error rate | sepal L | sepal W | petal L | petal W |
|---|---|---|---|---|---|---|
| 134 | virginica | 0.94 | 6.3 | 2.8 | 5.1 | 1.5 |
| 71 | versicolor | 0.92 | 5.9 | 3.2 | 4.8 | 1.8 |
| 84 | versicolor | 0.88 | 6.0 | 2.7 | 5.1 | 1.6 |
| 120 | virginica | 0.74 | 6.0 | 2.2 | 5.0 | 1.5 |
| 78 | versicolor | 0.72 | 6.7 | 3.0 | 5.0 | 1.7 |
| 107 | virginica | 0.72 | 4.9 | 2.5 | 4.5 | 1.7 |
| 73 | versicolor | 0.36 | 6.3 | 2.5 | 4.9 | 1.5 |
| 135 | virginica | 0.36 | 6.1 | 2.6 | 5.6 | 1.4 |
| 130 | virginica | 0.26 | 7.2 | 3.0 | 5.8 | 1.6 |

Samples 71, 84, 107, 120 and 134 are the same ones that show up in older papers on iris. Their petals sit right at petal length ≈ 5 cm and width ≈ 1.5-1.8 cm, which is where the two species overlap. With these four features, these flowers are simply ambiguous, and no model is going to fix that. This is roughly why every model tops out around 96-98%: about 3 to 5 of the 150 flowers are genuinely on the wrong side of the boundary.

![confusion](figures/02_confusion_best.png)

### 4.7 Conformal prediction sets

Logistic regression as the base model, 1000 random splits:

| method | target | coverage | setosa | versicolor | virginica | avg set size | empty sets |
|---|---|---|---|---|---|---|---|
| marginal | 0.80 | 0.827 | 0.981 | **0.750** | **0.750** | 0.83 | 17.1% |
| marginal | 0.90 | 0.935 | 0.992 | 0.907 | 0.905 | 0.96 | 4.5% |
| marginal | 0.95 | 0.978 | 0.999 | 0.961 | 0.974 | 1.06 | 0.4% |
| class-conditional | 0.80 | 0.871 | 0.869 | 0.870 | 0.873 | 0.89 | 11.1% |
| class-conditional | 0.90 | 0.937 | 0.935 | 0.935 | 0.940 | 0.99 | 3.4% |
| class-conditional | 0.95 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0% |

![conformal](figures/07_conformal.png)

Three findings I didn't expect going in:

1. **Marginal coverage hides per-class undercoverage.** At the 80% level the overall coverage looks fine (82.7%), but only because setosa is covered 98% of the time. Versicolor and virginica, the two species where uncertainty actually matters, are only covered 75% of the time. Class-conditional calibration fixes this.
2. **Class-conditional calibration needs enough data.** With 15 calibration flowers per species, the 95% per-class quantile is ceil(16 x 0.95)/15 > 1, so the method has to return all three species for every flower. You need at least 19 calibration points per class before 95% is achievable. This is the conformal guarantee behaving correctly, but it's an easy thing to miss.
3. **Empty sets are common at low confidence.** At 80%, 17% of flowers get an empty set, i.e. "none of the species look typical". That's a legitimate output, but in an app it needs explaining to the user.

The guarantee is about the average over calibration draws. For a single calibration set the realised coverage at the 90% level was below 84.4% in the worst 5% of splits, which is worth knowing when the calibration set is only 45 flowers.

## 5. Conclusions

- On iris, a well-specified simple model (LDA) is the best choice: highest accuracy, best calibrated probabilities, no hyperparameters, learns from 5 examples per class.
- Accuracy on a single 30-flower test set is too noisy to rank models. Repeated (nested) CV plus a corrected test should be the minimum.
- Most model differences on this dataset are within noise. The ceiling of ~97-98% is set by about five flowers that are ambiguous given these four measurements.
- Petal width alone gets 96%. Engineered ratio features do nothing measurable.
- For uncertainty, use class-conditional conformal prediction and make sure each class has enough calibration data for the level you want.

## 6. Limitations

- 150 flowers. Every number here has wide error bars, and the corrected t-test is itself approximate.
- The study is about this dataset. I'd expect the "simple models win" result to flip on bigger, messier data.
- The noise experiment uses isotropic Gaussian noise. Real measurement error is probably correlated (e.g. a person who measures one petal long will measure the other long too).
- Hyperparameter grids are small on purpose. A larger search might move the tree ensembles up by a point, though nested CV would keep that honest.

## References

- Anderson, E. (1935). The irises of the Gaspé Peninsula. *Bulletin of the American Iris Society*, 59, 2-5.
- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179-188.
- Bezdek, J. C., Keller, J. M., Krishnapuram, R., Kuncheva, L. I., & Pal, N. R. (1999). Will the real iris data please stand up? *IEEE Transactions on Fuzzy Systems*, 7(3), 368-369.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239-281.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7, 1-30.
- Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR*, 11, 2079-2107.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511.
