# Iris Flower Classification

![tests](https://github.com/Aranya2801/Iris-Flower-Classification/actions/workflows/tests.yml/badge.svg)

A careful look at a dataset everyone thinks is solved.

The first version of this repo did the usual thing: train ten models on one 80/20 split and report a leaderboard with two of them at 100%. When I went back to it I wanted to know how much of that was real. This version answers that properly, with nested cross-validation, a significance test that accounts for overlapping folds, an ablation of the features, learning curves, a measurement-noise experiment, and conformal prediction sets so the model can say "versicolor or virginica, can't tell" instead of guessing.

The full write-up with all tables is in **[REPORT.md](REPORT.md)**.

## Main findings

- **LDA is the best model** at 97.9% ± 3.7% (5x10-fold nested CV), with the best log loss as well. Logistic regression is at 96.1%, random forest at 95.3%. Most of the differences between models are not significant once you correct for fold overlap (Nadeau-Bengio test).
- **The old "100%" was split luck.** Over 2000 random 80/20 splits, logistic regression hits 100% about 23% of the time and drops to 90% or below 13% of the time.
- **Petal width alone gives 96%.** The engineered area/ratio features from v1 don't help (p > 0.3).
- **5 labelled flowers per species** are enough for LDA to reach 95%.
- **Five flowers (samples 71, 84, 107, 120, 134) are wrong for almost every model.** They sit in the versicolor/virginica overlap and set the ~98% ceiling.
- **Conformal prediction:** standard split conformal looks well calibrated overall but under-covers versicolor and virginica (75% instead of 80%) because setosa is easy. Calibrating per class fixes it, as long as there are enough calibration flowers per class.

![benchmark](figures/02_benchmark_boxplot.png)

| | |
|---|---|
| ![split luck](figures/03_split_luck.png) | ![conformal](figures/07_conformal.png) |
| ![learning curve](figures/05_learning_curve.png) | ![noise](figures/06_noise_robustness.png) |

## Running it

```bash
git clone https://github.com/Aranya2801/Iris-Flower-Classification.git
cd Iris-Flower-Classification
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                     # 12 tests, a few seconds
make experiments           # all 7 experiments, ~8 min (or run them one by one)
python experiments/02_benchmark.py --quick   # 1 repeat instead of 5
```

Each script in `experiments/` writes its numbers to `results/` and its plots to `figures/`. Everything is seeded, so you should get the same numbers I did (up to small differences between scikit-learn versions).

### Predicting a flower

```bash
$ python -m iris_study.predict 6.3 2.8 5.1 1.5 --alpha 0.05
predicted: versicolor
  setosa       0.000
  versicolor   0.841
  virginica    0.159
95% prediction set: {versicolor}
```

(That flower is sample 134, which is actually virginica, so this is a miss even at 95%. It's the hardest flower in the dataset: 94% of model runs get it wrong. Try `--alpha 0.2` and the set comes back empty, meaning neither species looks typical at that level.)

There's also a small Streamlit demo with sliders and a petal scatter plot:

```bash
pip install -e ".[app]"
streamlit run app.py
```

## Layout

```
iris_study/          the package
  data.py            loading, data audit, feature sets
  models.py          the 10 models and their (small) grids
  evaluation.py      nested CV, corrected t-test
  conformal.py       split / class-conditional conformal prediction
  predict.py         final model + CLI
experiments/         one script per question, numbered in the order of REPORT.md
results/             CSV/JSON outputs of the experiments
figures/             plots
tests/               pytest
data/iris.csv        Fisher's iris data (the corrected version, see REPORT.md section 2)
app.py               Streamlit demo
```

## Notes

- The data is Fisher's original version. The UCI copy has two well-known typos in samples 35 and 38; this file doesn't. Samples 102 and 143 are duplicates.
- The engineered features (`sepal_area`, `petal_area`, `sepal_petal_ratio`, `petal_aspect_ratio`) are still in `data.py` so the ablation can test them, but none of the final models use them.
- Sample numbers in the report are 1-indexed, to match how the iris literature refers to them.

## License

MIT
