from typing import Any, Dict

from DashAI.back.converters.hugging_face.pretrained_tool import (
    device_field,
    torch_device,
)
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


class XGBoostSchema(BaseSchema):
    """Hyperparameters of XGBoost with the library defaults."""

    n_estimators: search_space(
        int_field(ge=1, le=10000),
        fixed=100,
        low=50,
        high=1000,
        description=MultilingualString(
            en="Number of boosting rounds, one tree per round and class.",
            es="Número de rondas de boosting, un árbol por ronda y clase.",
            pt="Número de rodadas de boosting, uma árvore por rodada e classe.",
            de="Anzahl der Boosting Runden, ein Baum pro Runde und Klasse.",
            zh="提升轮数，每轮每个类别一棵树。",
        ),
        alias=MultilingualString(
            en="Number of trees",
            es="Número de árboles",
            pt="Número de árvores",
            de="Anzahl der Bäume",
            zh="树的数量",
        ),
    )
    max_depth: search_space(
        int_field(ge=1, le=20),
        fixed=6,
        low=3,
        high=10,
        description=MultilingualString(
            en="Maximum depth of each tree.",
            es="Profundidad máxima de cada árbol.",
            pt="Profundidade máxima de cada árvore.",
            de="Maximale Tiefe jedes Baums.",
            zh="每棵树的最大深度。",
        ),
        alias=MultilingualString(
            en="Max depth",
            es="Profundidad máxima",
            pt="Profundidade máxima",
            de="Maximale Tiefe",
            zh="最大深度",
        ),
    )
    learning_rate: search_space(
        float_field(gt=0.0, le=1.0),
        fixed=0.3,
        low=0.01,
        high=0.3,
        description=MultilingualString(
            en="Shrinkage applied to each new tree (eta).",
            es="Factor de reducción aplicado a cada árbol nuevo (eta).",
            pt="Fator de redução aplicado a cada nova árvore (eta).",
            de="Schrumpfung, die auf jeden neuen Baum angewendet wird (eta).",
            zh="应用于每棵新树的收缩率（eta）。",
        ),
        alias=MultilingualString(
            en="Learning rate",
            es="Tasa de aprendizaje",
            pt="Taxa de aprendizado",
            de="Lernrate",
            zh="学习率",
        ),
    )
    subsample: search_space(
        float_field(gt=0.0, le=1.0),
        fixed=1.0,
        low=0.5,
        high=1.0,
        description=MultilingualString(
            en="Fraction of rows sampled for each tree.",
            es="Fracción de filas muestreadas para cada árbol.",
            pt="Fração de linhas amostradas para cada árvore.",
            de="Anteil der Zeilen, der für jeden Baum gezogen wird.",
            zh="每棵树抽样的行比例。",
        ),
        alias=MultilingualString(
            en="Row subsample",
            es="Submuestreo de filas",
            pt="Subamostragem de linhas",
            de="Zeilenstichprobe",
            zh="行抽样比例",
        ),
    )
    colsample_bytree: search_space(
        float_field(gt=0.0, le=1.0),
        fixed=1.0,
        low=0.5,
        high=1.0,
        description=MultilingualString(
            en="Fraction of columns sampled for each tree.",
            es="Fracción de columnas muestreadas para cada árbol.",
            pt="Fração de colunas amostradas para cada árvore.",
            de="Anteil der Spalten, der für jeden Baum gezogen wird.",
            zh="每棵树抽样的列比例。",
        ),
        alias=MultilingualString(
            en="Column subsample",
            es="Submuestreo de columnas",
            pt="Subamostragem de colunas",
            de="Spaltenstichprobe",
            zh="列抽样比例",
        ),
    )
    min_child_weight: search_space(
        float_field(ge=0.0, le=1000.0),
        fixed=1.0,
        low=1.0,
        high=10.0,
        description=MultilingualString(
            en="Minimum sum of instance weight needed in a child.",
            es="Suma mínima de pesos de instancia necesaria en un hijo.",
            pt="Soma mínima de pesos de instância necessária em um filho.",
            de="Minimale Summe der Instanzgewichte in einem Kindknoten.",
            zh="子节点所需的最小样本权重和。",
        ),
        alias=MultilingualString(
            en="Min child weight",
            es="Peso mínimo del hijo",
            pt="Peso mínimo do filho",
            de="Minimales Kindgewicht",
            zh="最小子节点权重",
        ),
    )
    gamma: search_space(
        float_field(ge=0.0, le=100.0),
        fixed=0.0,
        low=0.0,
        high=5.0,
        description=MultilingualString(
            en="Minimum loss reduction needed to split a leaf.",
            es="Reducción mínima de la pérdida necesaria para dividir una hoja.",
            pt="Redução mínima da perda necessária para dividir uma folha.",
            de="Minimale Verlustreduktion, um ein Blatt zu teilen.",
            zh="分裂叶节点所需的最小损失减少量。",
        ),
        alias=MultilingualString(
            en="Gamma",
            es="Gamma",
            pt="Gamma",
            de="Gamma",
            zh="Gamma",
        ),
    )
    reg_alpha: search_space(
        float_field(ge=0.0, le=1000.0),
        fixed=0.0,
        low=0.0,
        high=10.0,
        description=MultilingualString(
            en="L1 regularization on leaf weights.",
            es="Regularización L1 sobre los pesos de las hojas.",
            pt="Regularização L1 sobre os pesos das folhas.",
            de="L1 Regularisierung der Blattgewichte.",
            zh="叶节点权重的 L1 正则化。",
        ),
        alias=MultilingualString(
            en="L1 regularization",
            es="Regularización L1",
            pt="Regularização L1",
            de="L1 Regularisierung",
            zh="L1 正则化",
        ),
    )
    reg_lambda: search_space(
        float_field(ge=0.0, le=1000.0),
        fixed=1.0,
        low=0.0,
        high=10.0,
        description=MultilingualString(
            en="L2 regularization on leaf weights.",
            es="Regularización L2 sobre los pesos de las hojas.",
            pt="Regularização L2 sobre os pesos das folhas.",
            de="L2 Regularisierung der Blattgewichte.",
            zh="叶节点权重的 L2 正则化。",
        ),
        alias=MultilingualString(
            en="L2 regularization",
            es="Regularización L2",
            pt="Regularização L2",
            de="L2 Regularisierung",
            zh="L2 正则化",
        ),
    )
    random_state: schema_field(
        int_field(ge=0),
        placeholder=0,
        description=MultilingualString(
            en="Seed for row and column sampling.",
            es="Semilla para el muestreo de filas y columnas.",
            pt="Semente para a amostragem de linhas e colunas.",
            de="Startwert für die Zeilen und Spaltenstichprobe.",
            zh="行列抽样的随机种子。",
        ),
        alias=MultilingualString(
            en="Random state",
            es="Semilla aleatoria",
            pt="Semente aleatória",
            de="Zufallsstartwert",
            zh="随机种子",
        ),
    )
    device: device_field()


class XGBoostEstimator(BoostedEstimator):
    """Maps the DashAI device label to the XGBoost ``device`` option."""

    def device_params(self) -> Dict[str, Any]:
        """Return the XGBoost device for the chosen label.

        Returns
        -------
        dict
            ``device`` set to ``"cuda:<index>"`` or ``"cpu"``.
        """
        return {"device": torch_device(self.device)}


class XGBoostClassifier(
    TabularClassificationModel, SklearnLikeClassifier, XGBoostEstimator
):
    """XGBoost gradient boosted trees for tabular classification."""

    SCHEMA = XGBoostSchema
    DISPLAY_NAME = MultilingualString(
        en="XGBoost classifier",
        es="Clasificador XGBoost",
        pt="Classificador XGBoost",
        de="XGBoost Klassifikator",
        zh="XGBoost 分类器",
    )
    DESCRIPTION = MultilingualString(
        en=(
            "Gradient boosted decision trees from XGBoost, a strong default for "
            "tabular data."
        ),
        es=(
            "Árboles de decisión con gradient boosting de XGBoost, una opción "
            "sólida para datos tabulares."
        ),
        pt=(
            "Árvores de decisão com gradient boosting do XGBoost, uma opção "
            "sólida para dados tabulares."
        ),
        de=(
            "Gradient Boosting Entscheidungsbäume von XGBoost, eine starke Wahl "
            "für tabellarische Daten."
        ),
        zh="来自 XGBoost 的梯度提升决策树，表格数据的可靠首选。",
    )
    COLOR = "#E65100"
    ICON = "Bolt"

    def estimator_class(self) -> type:
        """Return the XGBoost classifier class.

        Returns
        -------
        type
            ``xgboost.XGBClassifier``.
        """
        from xgboost import XGBClassifier as _XGBClassifier

        return _XGBClassifier


class XGBoostRegression(RegressionModel, SklearnLikeModel, XGBoostEstimator):
    """XGBoost gradient boosted trees for regression."""

    SCHEMA = XGBoostSchema
    DISPLAY_NAME = MultilingualString(
        en="XGBoost regression",
        es="Regresión XGBoost",
        pt="Regressão XGBoost",
        de="XGBoost Regression",
        zh="XGBoost 回归",
    )
    DESCRIPTION = MultilingualString(
        en="Gradient boosted decision trees from XGBoost for numeric targets.",
        es=(
            "Árboles de decisión con gradient boosting de XGBoost para objetivos "
            "numéricos."
        ),
        pt="Árvores de decisão com gradient boosting do XGBoost para alvos numéricos.",
        de="Gradient Boosting Entscheidungsbäume von XGBoost für numerische Zielwerte.",
        zh="来自 XGBoost 的梯度提升决策树，用于数值目标。",
    )
    COLOR = "#E65100"
    ICON = "Bolt"

    def estimator_class(self) -> type:
        """Return the XGBoost regressor class.

        Returns
        -------
        type
            ``xgboost.XGBRegressor``.
        """
        from xgboost import XGBRegressor as _XGBRegressor

        return _XGBRegressor
