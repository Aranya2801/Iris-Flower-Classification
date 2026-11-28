from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def scaled(est):
    return make_pipeline(StandardScaler(), est)


def get_models(seed=0):
    """name -> (estimator, param grid). Grids are small on purpose: with
    ~120 training rows per fold a big grid mostly just overfits the inner CV.
    Grid keys use the pipeline step names (lowercased class name)."""
    return {
        "LogReg": (
            scaled(LogisticRegression(max_iter=5000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
        ),
        "LDA": (LinearDiscriminantAnalysis(), {}),
        # plain QDA is a bit unstable on folds where a class has very low
        # variance in one feature, so let the inner CV pick a little shrinkage
        "QDA": (
            QuadraticDiscriminantAnalysis(),
            {"reg_param": [0.0, 0.01, 0.1]},
        ),
        "GaussianNB": (GaussianNB(), {}),
        "kNN": (
            scaled(KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15],
             "kneighborsclassifier__weights": ["uniform", "distance"]},
        ),
        # SVC(probability=True) is deprecated in recent sklearn; Platt scaling
        # through CalibratedClassifierCV is what it did internally anyway
        "SVM-RBF": (
            scaled(CalibratedClassifierCV(SVC(), ensemble=False)),
            {"calibratedclassifiercv__estimator__C": [0.1, 1, 10, 100],
             "calibratedclassifiercv__estimator__gamma": ["scale", 0.01, 0.1, 1]},
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=seed),
            {"max_depth": [2, 3, 4, None]},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=200, random_state=seed),
            {"max_depth": [3, None], "max_features": [1, 2]},
        ),
        "GradBoost": (
            GradientBoostingClassifier(random_state=seed),
            {"n_estimators": [50, 150], "max_depth": [1, 3],
             "learning_rate": [0.1]},
        ),
        "MLP": (
            scaled(MLPClassifier(hidden_layer_sizes=(16,), max_iter=3000,
                                 random_state=seed)),
            {"mlpclassifier__alpha": [1e-4, 1e-2, 1]},
        ),
    }
