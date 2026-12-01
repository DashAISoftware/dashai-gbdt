import pyarrow as pa
import pytest
from sklearn.datasets import load_diabetes, load_iris

from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.dataloaders.classes.dashai_dataset import to_dashai_dataset
from DashAI.back.types.categorical import Categorical
from DashAI.back.types.value_types import Float


def _float_types(frame):
    return {column: Float(arrow_type=pa.float64()) for column in frame.columns}


def _plain_names(frame):
    return frame.rename(
        columns=lambda name: name.replace(" (cm)", "").replace(" ", "_")
    )


def _iris_target(data):
    names = list(data.target_names)
    target = data.target.map(dict(enumerate(names))).to_frame("species")
    return to_dashai_dataset(target, types={"species": Categorical(values=names)})


@pytest.fixture(scope="session")
def iris():
    data = load_iris(as_frame=True)
    features = _plain_names(data.data)
    x = to_dashai_dataset(features, types=_float_types(features))
    return x, _iris_target(data)


@pytest.fixture(scope="session")
def iris_with_a_categorical_feature():
    data = load_iris(as_frame=True)
    features = _plain_names(data.data)
    types = _float_types(features)
    features["sepal_size"] = features["sepal_length"].map(
        lambda value: "long" if value > 5.8 else "short"
    )
    types["sepal_size"] = Categorical(values=["long", "short"])
    return to_dashai_dataset(features, types=types), _iris_target(data)


@pytest.fixture(scope="session")
def diabetes():
    data = load_diabetes(as_frame=True)
    features = _plain_names(data.data)
    target = data.target.to_frame("progression")
    x = to_dashai_dataset(features, types=_float_types(features))
    return x, to_dashai_dataset(target, types=_float_types(target))


@pytest.fixture
def make_model():
    def make(cls, **overrides):
        params = {
            name: value["fixed_value"] if isinstance(value, dict) else value
            for name, value in schema_placeholder_defaults(cls).items()
        }
        if "device" in params:
            params["device"] = "CPU"
        return cls(**{**params, **overrides})

    return make
