import inspect

import pytest
from pydantic import ValidationError

from DashAI.back.core.schema_fields.search_space import SEARCH_DTYPE_KEY
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.models import utils

from dashai_gbdt.catboost_models import (
    CatBoostClassifier,
    CatBoostRegression,
    CatBoostSchema,
)
from dashai_gbdt.lightgbm_models import (
    LightGBMClassifier,
    LightGBMRegression,
    LightGBMSchema,
)
from dashai_gbdt.perpetual_models import (
    PerpetualClassifier,
    PerpetualRegression,
    PerpetualSchema,
)
from dashai_gbdt.xgboost_models import (
    XGBoostClassifier,
    XGBoostRegression,
    XGBoostSchema,
)

PAIRS = [
    (XGBoostClassifier, XGBoostRegression, XGBoostSchema),
    (LightGBMClassifier, LightGBMRegression, LightGBMSchema),
    (CatBoostClassifier, CatBoostRegression, CatBoostSchema),
    (PerpetualClassifier, PerpetualRegression, PerpetualSchema),
]
MODELS = [cls for pair in PAIRS for cls in pair[:2]]
SEEDS = {"random_state", "random_seed", "seed"}

REJECTED = [
    (XGBoostSchema, "n_estimators", 0),
    (XGBoostSchema, "n_estimators", 10001),
    (XGBoostSchema, "max_depth", 0),
    (XGBoostSchema, "max_depth", 21),
    (XGBoostSchema, "learning_rate", 0.0),
    (XGBoostSchema, "learning_rate", 1.01),
    (XGBoostSchema, "subsample", 0.0),
    (XGBoostSchema, "colsample_bytree", 1.01),
    (XGBoostSchema, "min_child_weight", -0.1),
    (XGBoostSchema, "gamma", 100.1),
    (XGBoostSchema, "reg_alpha", -0.1),
    (XGBoostSchema, "reg_lambda", 1000.1),
    (XGBoostSchema, "random_state", -1),
    (XGBoostSchema, "device", "GPU 9: missing"),
    (LightGBMSchema, "n_estimators", 0),
    (LightGBMSchema, "num_leaves", 1),
    (LightGBMSchema, "num_leaves", 131073),
    (LightGBMSchema, "max_depth", -2),
    (LightGBMSchema, "max_depth", 65),
    (LightGBMSchema, "min_child_samples", 0),
    (LightGBMSchema, "subsample_freq", -1),
    (LightGBMSchema, "subsample_freq", 1001),
    (LightGBMSchema, "learning_rate", 0.0),
    (LightGBMSchema, "random_state", -1),
    (CatBoostSchema, "iterations", 0),
    (CatBoostSchema, "iterations", 10001),
    (CatBoostSchema, "depth", 0),
    (CatBoostSchema, "depth", 17),
    (CatBoostSchema, "learning_rate", 0.0),
    (CatBoostSchema, "learning_rate", 1.01),
    (CatBoostSchema, "l2_leaf_reg", -0.1),
    (CatBoostSchema, "random_seed", -1),
    (PerpetualSchema, "budget", 0.0),
    (PerpetualSchema, "budget", 5.01),
    (PerpetualSchema, "seed", -1),
]

ACCEPTED = [
    (XGBoostSchema, "n_estimators", 1),
    (XGBoostSchema, "n_estimators", 10000),
    (XGBoostSchema, "learning_rate", 1.0),
    (XGBoostSchema, "max_depth", 20),
    (LightGBMSchema, "max_depth", -1),
    (LightGBMSchema, "num_leaves", 2),
    (LightGBMSchema, "subsample_freq", 1000),
    (CatBoostSchema, "learning_rate", None),
    (CatBoostSchema, "depth", 16),
    (PerpetualSchema, "budget", 5.0),
]


def defaults_of(schema):
    cls = next(pair[0] for pair in PAIRS if pair[2] is schema)
    return schema_placeholder_defaults(cls)


@pytest.mark.parametrize("cls", MODELS)
def test_placeholder_defaults_validate(cls):
    cls.SCHEMA.model_validate(schema_placeholder_defaults(cls))


@pytest.mark.parametrize(("schema", "field", "value"), REJECTED)
def test_values_past_the_bounds_are_rejected(schema, field, value):
    with pytest.raises(ValidationError):
        schema.model_validate({**defaults_of(schema), field: value})


@pytest.mark.parametrize(("schema", "field", "value"), ACCEPTED)
def test_values_on_the_bounds_are_accepted(schema, field, value):
    values = schema.model_validate({**defaults_of(schema), field: value})
    validated = getattr(values, field)

    assert getattr(validated, "fixed_value", validated) == value


@pytest.mark.parametrize("cls", MODELS)
def test_seeds_are_fixed_and_every_other_number_is_searchable(cls):
    properties = cls.get_schema()["properties"]

    for name, prop in properties.items():
        searchable = SEARCH_DTYPE_KEY in prop
        if name in SEEDS or name in {"device", "subsample_freq"}:
            assert not searchable, name
        else:
            assert searchable, name


@pytest.mark.parametrize("cls", [XGBoostClassifier, CatBoostRegression])
def test_device_field_is_the_shared_dashai_field(cls):
    device = cls.get_schema()["properties"]["device"]

    assert device["enum"] == utils.DEVICE_ENUM
    assert device["placeholder"] == utils.DEVICE_PLACEHOLDER


def test_lightgbm_placeholders_are_the_library_defaults():
    from lightgbm import LGBMClassifier

    library = LGBMClassifier().get_params()
    ours = {
        name: value["fixed_value"] if isinstance(value, dict) else value
        for name, value in schema_placeholder_defaults(LightGBMClassifier).items()
    }

    for name, value in ours.items():
        if name != "random_state":
            assert library[name] == value, name


def test_perpetual_placeholders_are_the_library_defaults():
    from perpetual import PerpetualClassifier as LibraryClassifier

    signature = inspect.signature(LibraryClassifier.__init__).parameters
    ours = schema_placeholder_defaults(PerpetualClassifier)

    assert ours["budget"]["fixed_value"] == signature["budget"].default
    assert ours["seed"] == signature["seed"].default
