from DashAI.back.core.schema_fields import (
    BaseSchema,
    float_field,
    int_field,
    schema_field,
    search_space,
)
from DashAI.back.core.utils import MultilingualString
from DashAI.back.models.regression_model import RegressionModel
from DashAI.back.models.scikit_learn.sklearn_like_classifier import (
    SklearnLikeClassifier,
)
from DashAI.back.models.scikit_learn.sklearn_like_model import SklearnLikeModel
from DashAI.back.models.tabular_classification_model import (
    TabularClassificationModel,
)

from dashai_gbdt.boosted_estimator import BoostedEstimator


class PerpetualSchema(BaseSchema):
    """Hyperparameters of PerpetualBooster with the library defaults."""

    budget: search_space(
        float_field(gt=0.0, le=5.0),
        fixed=0.5,
        low=0.5,
        high=2.0,
        description=MultilingualString(
            en=(
                "How much the model may learn. Start at 0.5 and raise it toward "
                "1.0 for more accuracy and longer training."
            ),
            es=(
                "Cuánto puede aprender el modelo. Comience en 0.5 y súbalo hacia "
                "1.0 para más precisión y un entrenamiento más largo."
            ),
            pt=(
                "Quanto o modelo pode aprender. Comece em 0.5 e aumente até 1.0 "
                "para mais precisão e um treinamento mais longo."
            ),
            de=(
                "Wie viel das Modell lernen darf. Mit 0.5 beginnen und für mehr "
                "Genauigkeit und längeres Training Richtung 1.0 erhöhen."
            ),
            zh="模型可学习的程度。从 0.5 开始，提高到 1.0 可获得更高精度，但训练更久。",
        ),
        alias=MultilingualString(
            en="Budget",
            es="Presupuesto",
            pt="Orçamento",
            de="Budget",
            zh="预算",
        ),
    )
    seed: schema_field(
        int_field(ge=0),
        placeholder=0,
        description=MultilingualString(
            en="Seed for the random parts of training.",
            es="Semilla para las partes aleatorias del entrenamiento.",
            pt="Semente para as partes aleatórias do treinamento.",
            de="Startwert für die zufälligen Teile des Trainings.",
            zh="训练中随机部分的随机种子。",
        ),
        alias=MultilingualString(
            en="Seed",
            es="Semilla",
            pt="Semente",
            de="Startwert",
            zh="随机种子",
        ),
    )


class PerpetualEstimator(BoostedEstimator):
    """Builds PerpetualBooster estimators, which run on the CPU only."""


class PerpetualClassifier(
    TabularClassificationModel, SklearnLikeClassifier, PerpetualEstimator
):
    """PerpetualBooster gradient boosting for tabular classification."""

    SCHEMA = PerpetualSchema
    DISPLAY_NAME = MultilingualString(
        en="Perpetual classifier",
        es="Clasificador Perpetual",
        pt="Classificador Perpetual",
        de="Perpetual Klassifikator",
        zh="Perpetual 分类器",
    )
    DESCRIPTION = MultilingualString(
        en=(
            "Gradient boosting from PerpetualBooster that needs no hyperparameter "
            "tuning, only a budget."
        ),
        es=(
            "Gradient boosting de PerpetualBooster que no necesita ajuste de "
            "hiperparámetros, solo un presupuesto."
        ),
        pt=(
            "Gradient boosting do PerpetualBooster que não precisa de ajuste de "
            "hiperparâmetros, apenas um orçamento."
        ),
        de=(
            "Gradient Boosting von PerpetualBooster, das keine "
            "Hyperparameterabstimmung braucht, nur ein Budget."
        ),
        zh="来自 PerpetualBooster 的梯度提升，无需调参，只需设置预算。",
    )
    COLOR = "#00897B"
    ICON = "Speed"

    def estimator_class(self) -> type:
        """Return the PerpetualBooster classifier class.

        Returns
        -------
        type
            ``perpetual.PerpetualClassifier``.
        """
        from perpetual import PerpetualClassifier as _PerpetualClassifier

        return _PerpetualClassifier


class PerpetualRegression(RegressionModel, SklearnLikeModel, PerpetualEstimator):
    """PerpetualBooster gradient boosting for regression."""

    SCHEMA = PerpetualSchema
    DISPLAY_NAME = MultilingualString(
        en="Perpetual regression",
        es="Regresión Perpetual",
        pt="Regressão Perpetual",
        de="Perpetual Regression",
        zh="Perpetual 回归",
    )
    DESCRIPTION = MultilingualString(
        en=(
            "Gradient boosting from PerpetualBooster for numeric targets, with no "
            "hyperparameter tuning."
        ),
        es=(
            "Gradient boosting de PerpetualBooster para objetivos numéricos, sin "
            "ajuste de hiperparámetros."
        ),
        pt=(
            "Gradient boosting do PerpetualBooster para alvos numéricos, sem "
            "ajuste de hiperparâmetros."
        ),
        de=(
            "Gradient Boosting von PerpetualBooster für numerische Zielwerte, "
            "ohne Hyperparameterabstimmung."
        ),
        zh="来自 PerpetualBooster 的梯度提升，用于数值目标，无需调参。",
    )
    COLOR = "#00897B"
    ICON = "Speed"

    def estimator_class(self) -> type:
        """Return the PerpetualBooster regressor class.

        Returns
        -------
        type
            ``perpetual.PerpetualRegressor``.
        """
        from perpetual import PerpetualRegressor as _PerpetualRegressor

        return _PerpetualRegressor
