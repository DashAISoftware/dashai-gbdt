from typing import Any, Dict

from DashAI.back.converters.hugging_face.pretrained_tool import device_field
from DashAI.back.core.schema_fields import (
    BaseSchema,
    float_field,
    int_field,
    none_type,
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

from dashai_gbdt.boosted_estimator import BoostedEstimator, gpu_index


class CatBoostSchema(BaseSchema):
    """Hyperparameters of CatBoost with the library defaults."""

    iterations: search_space(
        int_field(ge=1, le=10000),
        fixed=1000,
        low=100,
        high=2000,
        description=MultilingualString(
            en="Number of boosting iterations, one tree each.",
            es="Número de iteraciones de boosting, un árbol en cada una.",
            pt="Número de iterações de boosting, uma árvore em cada uma.",
            de="Anzahl der Boosting Iterationen, je ein Baum.",
            zh="提升迭代次数，每次迭代一棵树。",
        ),
        alias=MultilingualString(
            en="Iterations",
            es="Iteraciones",
            pt="Iterações",
            de="Iterationen",
            zh="迭代次数",
        ),
    )
    learning_rate: search_space(
        none_type(float_field(gt=0.0, le=1.0)),
        fixed=None,
        low=0.01,
        high=0.3,
        description=MultilingualString(
            en=(
                "Shrinkage applied to each new tree. Leave it empty to let "
                "CatBoost pick it from the data."
            ),
            es=(
                "Factor de reducción aplicado a cada árbol nuevo. Déjelo vacío "
                "para que CatBoost lo elija según los datos."
            ),
            pt=(
                "Fator de redução aplicado a cada nova árvore. Deixe vazio para "
                "que o CatBoost o escolha a partir dos dados."
            ),
            de=(
                "Schrumpfung, die auf jeden neuen Baum angewendet wird. Leer "
                "lassen, damit CatBoost sie aus den Daten wählt."
            ),
            zh="应用于每棵新树的收缩率。留空则由 CatBoost 根据数据自动选择。",
        ),
        alias=MultilingualString(
            en="Learning rate",
            es="Tasa de aprendizaje",
            pt="Taxa de aprendizado",
            de="Lernrate",
            zh="学习率",
        ),
    )
    depth: search_space(
        int_field(ge=1, le=16),
        fixed=6,
        low=4,
        high=10,
        description=MultilingualString(
            en="Depth of each symmetric tree.",
            es="Profundidad de cada árbol simétrico.",
            pt="Profundidade de cada árvore simétrica.",
            de="Tiefe jedes symmetrischen Baums.",
            zh="每棵对称树的深度。",
        ),
        alias=MultilingualString(
            en="Depth",
            es="Profundidad",
            pt="Profundidade",
            de="Tiefe",
            zh="深度",
        ),
    )
    l2_leaf_reg: search_space(
        float_field(ge=0.0, le=1000.0),
        fixed=3.0,
        low=1.0,
        high=10.0,
        description=MultilingualString(
            en="L2 regularization on leaf values.",
            es="Regularización L2 sobre los valores de las hojas.",
            pt="Regularização L2 sobre os valores das folhas.",
            de="L2 Regularisierung der Blattwerte.",
            zh="叶节点值的 L2 正则化。",
        ),
        alias=MultilingualString(
            en="L2 regularization",
            es="Regularización L2",
            pt="Regularização L2",
            de="L2 Regularisierung",
            zh="L2 正则化",
        ),
    )
    random_seed: schema_field(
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
            en="Random seed",
            es="Semilla aleatoria",
            pt="Semente aleatória",
            de="Zufallsstartwert",
            zh="随机种子",
        ),
    )
    device: device_field()


class CatBoostEstimator(BoostedEstimator):
    """Keeps CatBoost quiet and maps the device label to ``task_type``."""

    def fixed_params(self) -> Dict[str, Any]:
        """Return the options that keep CatBoost from writing files or logs.

        Returns
        -------
        dict
            ``allow_writing_files`` off and a silent logging level.
        """
        return {"allow_writing_files": False, "logging_level": "Silent"}

    def device_params(self) -> Dict[str, Any]:
        """Return the CatBoost device options for the chosen label.

        Returns
        -------
        dict
            ``task_type`` ``"GPU"`` with ``devices`` set to the GPU index, or
            ``task_type`` ``"CPU"``.
        """
        index = gpu_index(self.device)
        if index >= 0:
            return {"task_type": "GPU", "devices": str(index)}
        return {"task_type": "CPU"}


class CatBoostClassifier(
    TabularClassificationModel, SklearnLikeClassifier, CatBoostEstimator
):
    """CatBoost gradient boosted trees for tabular classification."""

    SCHEMA = CatBoostSchema
    DISPLAY_NAME = MultilingualString(
        en="CatBoost classifier",
        es="Clasificador CatBoost",
        pt="Classificador CatBoost",
        de="CatBoost Klassifikator",
        zh="CatBoost 分类器",
    )
    DESCRIPTION = MultilingualString(
        en=(
            "Gradient boosting on symmetric trees from CatBoost, accurate with "
            "little tuning."
        ),
        es=(
            "Gradient boosting sobre árboles simétricos de CatBoost, preciso con "
            "poco ajuste."
        ),
        pt=(
            "Gradient boosting sobre árvores simétricas do CatBoost, preciso com "
            "pouco ajuste."
        ),
        de=(
            "Gradient Boosting auf symmetrischen Bäumen von CatBoost, genau mit "
            "wenig Abstimmung."
        ),
        zh="来自 CatBoost 的对称树梯度提升，无需太多调参即可获得较高精度。",
    )
    COLOR = "#FBC02D"
    ICON = "Park"

    def estimator_class(self) -> type:
        """Return the CatBoost classifier class.

        Returns
        -------
        type
            ``catboost.CatBoostClassifier``.
        """
        from catboost import CatBoostClassifier as _CatBoostClassifier

        return _CatBoostClassifier


class CatBoostRegression(RegressionModel, SklearnLikeModel, CatBoostEstimator):
    """CatBoost gradient boosted trees for regression."""

    SCHEMA = CatBoostSchema
    DISPLAY_NAME = MultilingualString(
        en="CatBoost regression",
        es="Regresión CatBoost",
        pt="Regressão CatBoost",
        de="CatBoost Regression",
        zh="CatBoost 回归",
    )
    DESCRIPTION = MultilingualString(
        en="Gradient boosting on symmetric trees from CatBoost for numeric targets.",
        es=(
            "Gradient boosting sobre árboles simétricos de CatBoost para "
            "objetivos numéricos."
        ),
        pt=(
            "Gradient boosting sobre árvores simétricas do CatBoost para alvos "
            "numéricos."
        ),
        de=(
            "Gradient Boosting auf symmetrischen Bäumen von CatBoost für "
            "numerische Zielwerte."
        ),
        zh="来自 CatBoost 的对称树梯度提升，用于数值目标。",
    )
    COLOR = "#FBC02D"
    ICON = "Park"

    def estimator_class(self) -> type:
        """Return the CatBoost regressor class.

        Returns
        -------
        type
            ``catboost.CatBoostRegressor``.
        """
        from catboost import CatBoostRegressor as _CatBoostRegressor

        return _CatBoostRegressor
