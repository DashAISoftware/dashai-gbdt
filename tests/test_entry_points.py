from importlib.metadata import entry_points

from DashAI.back.dependencies.registry.component_registry import ComponentRegistry
from DashAI.back.tasks.regression_task import RegressionTask
from DashAI.back.tasks.tabular_classification_task import TabularClassificationTask

from dashai_gbdt import (
    catboost_models,
    lightgbm_models,
    perpetual_models,
    xgboost_models,
)

PACKAGE = "dashai_gbdt"
CLASSIFIERS = [
    xgboost_models.XGBoostClassifier,
    lightgbm_models.LightGBMClassifier,
    catboost_models.CatBoostClassifier,
    perpetual_models.PerpetualClassifier,
]
REGRESSIONS = [
    xgboost_models.XGBoostRegression,
    lightgbm_models.LightGBMRegression,
    catboost_models.CatBoostRegression,
    perpetual_models.PerpetualRegression,
]
MODELS = CLASSIFIERS + REGRESSIONS
MODEL_NAMES = {cls.__name__ for cls in MODELS}
MIXIN_NAMES = {
    "BoostedEstimator",
    "XGBoostEstimator",
    "LightGBMEstimator",
    "CatBoostEstimator",
    "PerpetualEstimator",
}


def plugin_entry_points():
    return [
        point
        for point in entry_points(group="dashai.plugins")
        if point.value.startswith(f"{PACKAGE}.")
    ]


def test_entry_points_are_exactly_the_eight_models():
    assert {point.name for point in plugin_entry_points()} == MODEL_NAMES
    assert len(plugin_entry_points()) == len(MODELS)


def test_each_entry_point_loads_the_class_it_is_named_after():
    for point in plugin_entry_points():
        assert point.load().__name__ == point.name


def test_startup_discovery_lists_each_model_once_and_no_mixin(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.initial_components import get_initial_components

    names = [component.__name__ for component in get_initial_components()]

    for name in MODEL_NAMES:
        assert names.count(name) == 1, name
    assert MIXIN_NAMES.isdisjoint(names)


def test_get_available_plugins_lists_exactly_the_models(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.plugins.utils import get_available_plugins

    plugins = [
        cls for cls in get_available_plugins() if cls.__module__.startswith(PACKAGE)
    ]

    assert sorted(cls.__name__ for cls in plugins) == sorted(MODEL_NAMES)


def test_models_register_as_models_of_their_task():
    registry = ComponentRegistry(
        initial_components=[TabularClassificationTask, RegressionTask, *MODELS]
    )

    for cls, task in [(cls, "TabularClassificationTask") for cls in CLASSIFIERS] + [
        (cls, "RegressionTask") for cls in REGRESSIONS
    ]:
        assert registry[cls.__name__]["type"] == "Model"
        related = {
            item["name"] for item in registry.get_related_components(cls.__name__)
        }
        assert related == {task}, cls.__name__


def test_regressions_stay_out_of_the_sklearn_regressor_family():
    registry = ComponentRegistry(initial_components=[RegressionTask, *REGRESSIONS])

    children = registry.get_child_components("SklearnLikeRegressor", recursive=True)

    assert children == []
