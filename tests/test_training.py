import numpy as np
import pytest

from DashAI.back.metrics.classification.accuracy import Accuracy
from DashAI.back.metrics.regression.r2 import R2

from dashai_gbdt.catboost_models import CatBoostClassifier, CatBoostRegression
from dashai_gbdt.lightgbm_models import LightGBMClassifier, LightGBMRegression
from dashai_gbdt.perpetual_models import PerpetualClassifier, PerpetualRegression
from dashai_gbdt.xgboost_models import XGBoostClassifier, XGBoostRegression

CLASSIFIERS = [
    XGBoostClassifier,
    LightGBMClassifier,
    CatBoostClassifier,
    PerpetualClassifier,
]
REGRESSIONS = [
    XGBoostRegression,
    LightGBMRegression,
    CatBoostRegression,
    PerpetualRegression,
]


def xgboost_rounds(model):
    return model.estimator.get_booster().num_boosted_rounds()


def lightgbm_rounds(model):
    return model.estimator.booster_.current_iteration()


def catboost_rounds(model):
    return model.estimator.tree_count_


ROUNDS = [
    (XGBoostClassifier, "n_estimators", xgboost_rounds),
    (XGBoostRegression, "n_estimators", xgboost_rounds),
    (LightGBMClassifier, "n_estimators", lightgbm_rounds),
    (LightGBMRegression, "n_estimators", lightgbm_rounds),
    (CatBoostClassifier, "iterations", catboost_rounds),
    (CatBoostRegression, "iterations", catboost_rounds),
]


def data_for(cls, iris, diabetes):
    return iris if cls in CLASSIFIERS else diabetes


@pytest.mark.parametrize("cls", CLASSIFIERS)
def test_classifier_predicts_a_probability_per_class(cls, iris, make_model):
    x, y = iris
    model = make_model(cls)

    model.train(x, y)
    probabilities = model.predict(x)

    assert probabilities.shape == (150, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert Accuracy.score(model.prepare_output(y), probabilities) > 0.9


@pytest.mark.parametrize("cls", REGRESSIONS)
def test_regression_predicts_one_finite_value_per_row(cls, diabetes, make_model):
    x, y = diabetes
    model = make_model(cls)

    model.train(x, y)
    predictions = model.predict(x)

    assert predictions.shape == (442,)
    assert np.isfinite(predictions).all()
    assert R2.score(model.prepare_output(y), predictions) > 0.5


@pytest.mark.parametrize("cls", CLASSIFIERS)
def test_categorical_features_are_encoded_before_fitting(
    cls, iris_with_a_categorical_feature, make_model
):
    x, y = iris_with_a_categorical_feature
    model = make_model(cls)

    model.train(x, y)

    assert model.predict(x).shape == (150, 3)


@pytest.mark.parametrize("cls", CLASSIFIERS + REGRESSIONS)
def test_saved_model_loads_with_the_same_predictions(
    cls, iris, diabetes, make_model, tmp_path
):
    x, y = data_for(cls, iris, diabetes)
    model = make_model(cls)
    model.train(x, y)
    path = tmp_path / "model"

    model.save(str(path))
    loaded = cls.load(str(path))

    assert type(loaded) is cls
    assert np.array_equal(loaded.predict(x), model.predict(x))


@pytest.mark.parametrize(("cls", "field", "rounds"), ROUNDS)
def test_trial_values_set_as_attributes_are_used_on_retraining(
    cls, field, rounds, iris, diabetes, make_model
):
    x, y = data_for(cls, iris, diabetes)
    model = make_model(cls, **{field: 7})
    model.train(x, y)
    assert rounds(model) == 7

    setattr(model, field, 5)
    model.train(x, y)

    assert rounds(model) == 5


@pytest.mark.parametrize("cls", [PerpetualClassifier, PerpetualRegression])
def test_perpetual_receives_the_budget_and_seed(cls, iris, diabetes, make_model):
    x, y = data_for(cls, iris, diabetes)
    model = make_model(cls, budget=1.0, seed=3)

    model.train(x, y)

    assert model.estimator.budget == 1.0
    assert model.estimator.seed == 3


def test_catboost_writes_no_training_files(iris, make_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x, y = iris
    model = make_model(CatBoostClassifier, iterations=5)

    model.train(x, y)

    assert list(tmp_path.iterdir()) == []
