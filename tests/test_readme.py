import re
from pathlib import Path

import pytest

from DashAI.back.models import utils

from dashai_gbdt.catboost_models import CatBoostClassifier, CatBoostRegression
from dashai_gbdt.lightgbm_models import LightGBMClassifier, LightGBMRegression
from dashai_gbdt.perpetual_models import PerpetualClassifier, PerpetualRegression
from dashai_gbdt.xgboost_models import XGBoostClassifier, XGBoostRegression

README = Path(__file__).resolve().parents[1] / "README.md"
MODELS = [
    XGBoostClassifier,
    XGBoostRegression,
    LightGBMClassifier,
    LightGBMRegression,
    CatBoostClassifier,
    CatBoostRegression,
    PerpetualClassifier,
    PerpetualRegression,
]
TYPES = {"integer": "integer", "number": "float"}


def text():
    return README.read_text(encoding="utf-8")


def section(title):
    return text().split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def parameter_tables():
    tables = {}
    for block in section("Parameters").split("\n### ")[1:]:
        heading, body = block.split("\n", 1)
        rows = {}
        for line in body.splitlines():
            if line.startswith("| `"):
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                rows[cells[0].strip("`")] = cells[1:]
        for name in re.findall(r"`(\w+)`", heading):
            tables[name] = rows
    return tables


def number(value):
    return str(int(value)) if float(value).is_integer() else str(value)


def allowed(schema):
    if "exclusiveMinimum" in schema:
        return (
            f"greater than {number(schema['exclusiveMinimum'])}, "
            f"at most {number(schema['maximum'])}"
        )
    if "maximum" in schema:
        return f"{number(schema['minimum'])} to {number(schema['maximum'])}"
    return f"at least {number(schema['minimum'])}"


def expected_row(name, prop):
    description = prop["description"].en
    if name == "device":
        assert prop["enum"] == utils.DEVICE_ENUM
        assert prop["placeholder"] == utils.DEVICE_PLACEHOLDER
        return [
            "choice",
            "first detected GPU, else CPU",
            "`CPU` or a detected GPU",
        ], description
    placeholder = prop["placeholder"]
    default = (
        placeholder["fixed_value"] if isinstance(placeholder, dict) else placeholder
    )
    if "anyOf" in prop:
        branch = next(b for b in prop["anyOf"] if b.get("type") != "null")
        return [
            f"{TYPES[branch['type']]}, optional",
            "empty" if default is None else number(default),
            f"{allowed(branch)}, or empty",
        ], description
    return [TYPES[prop["type"]], number(default), allowed(prop)], description


@pytest.mark.parametrize("cls", MODELS)
def test_parameter_table_lists_the_schema_fields_in_order(cls):
    rows = parameter_tables()[cls.__name__]

    assert list(rows) == list(cls.get_schema()["properties"])


@pytest.mark.parametrize("cls", MODELS)
def test_parameter_table_matches_the_schema(cls):
    rows = parameter_tables()[cls.__name__]

    for name, prop in cls.get_schema()["properties"].items():
        cells, description = expected_row(name, prop)
        assert rows[name][:3] == cells, name
        assert description.startswith(rows[name][3]), name


def test_device_rows_only_name_the_device():
    for rows in parameter_tables().values():
        if "device" in rows:
            assert rows["device"][3] == "Device the model runs on."


def test_sections_follow_the_owner_order():
    titles = [line for line in text().splitlines() if line.startswith("## ")]

    positions = [
        titles.index(title)
        for title in ("## References", "## Parameters", "## License")
    ]
    assert positions == sorted(positions)
    assert titles[-1] == "## License"
