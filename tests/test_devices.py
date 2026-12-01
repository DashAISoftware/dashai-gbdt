import pytest

from DashAI.back.models import utils

from dashai_gbdt.catboost_models import CatBoostClassifier, CatBoostRegression
from dashai_gbdt.lightgbm_models import LightGBMClassifier, LightGBMRegression
from dashai_gbdt.perpetual_models import PerpetualClassifier, PerpetualRegression
from dashai_gbdt.xgboost_models import XGBoostClassifier, XGBoostRegression

FAKE_GPU = "GPU 0: Fake GPU - Compute Capability 9.0"
OTHER_MACHINE_GPU = "GPU 1: Another GPU - Compute Capability 8.6"


@pytest.fixture(autouse=True)
def fake_gpu(monkeypatch):
    monkeypatch.setitem(utils.DEVICE_TO_IDX, FAKE_GPU, 0)


@pytest.mark.parametrize(
    ("cls", "label", "expected"),
    [
        (XGBoostClassifier, FAKE_GPU, {"device": "cuda:0"}),
        (XGBoostRegression, "CPU", {"device": "cpu"}),
        (XGBoostClassifier, OTHER_MACHINE_GPU, {"device": "cpu"}),
        (CatBoostClassifier, FAKE_GPU, {"task_type": "GPU", "devices": "0"}),
        (CatBoostRegression, "CPU", {"task_type": "CPU"}),
        (CatBoostRegression, OTHER_MACHINE_GPU, {"task_type": "CPU"}),
    ],
)
def test_device_label_picks_the_library_device(cls, label, expected, make_model):
    model = make_model(cls, device=label)

    estimator = model.estimator_class()(**model.estimator_params())

    params = estimator.get_params()
    assert {name: params.get(name) for name in expected} == expected


@pytest.mark.parametrize(
    "cls",
    [LightGBMClassifier, LightGBMRegression, PerpetualClassifier, PerpetualRegression],
)
def test_cpu_only_libraries_have_no_device_field(cls):
    assert "device" not in cls.get_schema()["properties"]


@pytest.mark.parametrize("cls", [LightGBMClassifier, LightGBMRegression])
def test_lightgbm_trains_on_the_cpu(cls, iris, diabetes, make_model):
    x, y = iris if cls is LightGBMClassifier else diabetes
    model = make_model(cls, n_estimators=3)

    model.train(x, y)

    assert model.estimator.get_params()["device_type"] == "cpu"
