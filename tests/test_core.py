import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

from iris_study.conformal import SplitConformal, coverage_and_size
from iris_study.data import (ENGINEERED, FEATURES, add_ratio_features, audit,
                             get_xy, load_iris)
from iris_study.evaluation import corrected_ttest, nested_cv
from iris_study.models import get_models


@pytest.fixture(scope="module")
def df():
    return load_iris()


def test_data_shape_and_balance(df):
    assert df.shape[0] == 150
    assert df.species.value_counts().tolist() == [50, 50, 50]
    assert df[FEATURES].isna().sum().sum() == 0
    assert (df[FEATURES] > 0).all().all()


def test_audit_finds_known_duplicate(df):
    rep = audit(df)
    # rows 102 and 143 (1-indexed) are the same virginica flower
    assert rep["duplicate_rows"] == [101, 142]
    assert rep["version"].startswith("Fisher")


def test_engineered_features(df):
    ext = add_ratio_features(df)
    assert set(ENGINEERED) <= set(ext.columns)
    row = ext.iloc[0]
    assert row.petal_area == pytest.approx(1.4 * 0.2)
    assert row.sepal_petal_ratio == pytest.approx(5.1 / 1.4)
    X, _ = get_xy(df, FEATURES + ENGINEERED)  # should add them on the fly
    assert X.shape == (150, 8)


def test_setosa_is_linearly_separable():
    X, y = get_xy()
    clf = LogisticRegression(C=100, max_iter=5000).fit(X, y == 0)
    assert clf.score(X, y == 0) == 1.0


def test_all_models_fit_and_predict():
    X, y = get_xy()
    for name, (est, grid) in get_models().items():
        m = est.fit(X, y)
        assert m.predict(X[:5]).shape == (5,), name
        p = m.predict_proba(X[:5])
        assert np.allclose(p.sum(1), 1), name


def test_nested_cv_runs_and_is_reasonable():
    X, y = get_xy()
    est, grid = get_models()["LDA"]
    folds, oof = nested_cv(est, grid, X, y, n_splits=5, n_repeats=1)
    assert len(folds) == 5
    assert (oof >= 0).all()  # every sample got a prediction
    assert folds.accuracy.mean() > 0.95


def test_nested_cv_is_deterministic():
    X, y = get_xy()
    est, grid = get_models()["kNN"]
    a, _ = nested_cv(est, grid, X, y, n_splits=5, n_repeats=1, seed=1)
    b, _ = nested_cv(est, grid, X, y, n_splits=5, n_repeats=1, seed=1)
    assert np.array_equal(a.accuracy, b.accuracy)


def test_corrected_ttest_is_more_conservative_than_naive():
    rng = np.random.default_rng(0)
    a = 0.96 + 0.03 * rng.standard_normal(50)
    b = a - 0.01 + 0.02 * rng.standard_normal(50)
    _, t_corr, p_corr = corrected_ttest(a, b, n_train=135, n_test=15)
    d = a - b
    t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    assert abs(t_corr) < abs(t_naive)
    assert 0 <= p_corr <= 1


def test_corrected_ttest_identical_inputs():
    a = np.full(10, 0.9)
    assert corrected_ttest(a, a, 135, 15)[2] == 1.0


def test_conformal_coverage_roughly_holds():
    X, y = get_xy()
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(100):
        idx = rng.permutation(150)
        tr, cal, te = idx[:60], idx[60:105], idx[105:]
        cp = SplitConformal(LinearDiscriminantAnalysis(), alpha=0.1)
        sets = cp.fit(X[tr], y[tr], X[cal], y[cal]).predict_set(X[te])
        covs.append(coverage_and_size(sets, y[te])[0])
    # guarantee is >= 0.9 on average; allow some Monte Carlo slack
    assert np.mean(covs) > 0.88


def test_conformal_too_few_calibration_points_gives_full_sets():
    X, y = get_xy()
    idx = np.r_[0:5, 50:55, 100:105]  # 15 calibration points
    cp = SplitConformal(LinearDiscriminantAnalysis(), alpha=0.01)
    cp.fit(X, y, X[idx], y[idx])
    assert cp.predict_set(X[:3]).all()


def test_predict_cli_helpers(tmp_path):
    from iris_study.predict import predict, train
    bundle = train(path=tmp_path / "m.joblib")
    r = predict([5.1, 3.5, 1.4, 0.2], bundle=bundle)[0]
    assert r["species"] == "setosa"
    assert r["prediction_set"] == ["setosa"]
    # a flower right on the versicolor/virginica boundary
    r = predict([6.3, 2.8, 5.1, 1.5], alpha=0.05, bundle=bundle)[0]
    assert r["species"] in ("versicolor", "virginica")
    with pytest.raises(ValueError):
        predict([1, 2, 3], bundle=bundle)
