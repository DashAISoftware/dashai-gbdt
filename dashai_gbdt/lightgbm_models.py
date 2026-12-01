from typing import Any, Dict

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


class LightGBMSchema(BaseSchema):
    """Hyperparameters of LightGBM with the library defaults."""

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
    learning_rate: search_space(
        float_field(gt=0.0, le=1.0),
        fixed=0.1,
        low=0.01,
        high=0.3,
        description=MultilingualString(
            en="Shrinkage applied to each new tree.",
            es="Factor de reducción aplicado a cada árbol nuevo.",
            pt="Fator de redução aplicado a cada nova árvore.",
            de="Schrumpfung, die auf jeden neuen Baum angewendet wird.",
            zh="应用于每棵新树的收缩率。",
        ),
        alias=MultilingualString(
            en="Learning rate",
            es="Tasa de aprendizaje",
            pt="Taxa de aprendizado",
            de="Lernrate",
            zh="学习率",
        ),
    )
    num_leaves: search_space(
        int_field(ge=2, le=131072),
        fixed=31,
        low=8,
        high=256,
        description=MultilingualString(
            en="Maximum number of leaves in each tree.",
            es="Número máximo de hojas en cada árbol.",
            pt="Número máximo de folhas em cada árvore.",
            de="Maximale Anzahl der Blätter jedes Baums.",
            zh="每棵树的最大叶节点数。",
        ),
        alias=MultilingualString(
            en="Number of leaves",
            es="Número de hojas",
            pt="Número de folhas",
            de="Anzahl der Blätter",
            zh="叶节点数",
        ),
    )
    max_depth: search_space(
        int_field(ge=-1, le=64),
        fixed=-1,
        low=3,
        high=12,
        description=MultilingualString(
            en="Maximum depth of each tree. -1 means no limit.",
            es="Profundidad máxima de cada árbol. -1 significa sin límite.",
            pt="Profundidade máxima de cada árvore. -1 significa sem limite.",
            de="Maximale Tiefe jedes Baums. -1 bedeutet keine Grenze.",
            zh="每棵树的最大深度。-1 表示不限制。",
        ),
        alias=MultilingualString(
            en="Max depth",
            es="Profundidad máxima",
            pt="Profundidade máxima",
            de="Maximale Tiefe",
            zh="最大深度",
        ),
    )
    min_child_samples: search_space(
        int_field(ge=1, le=100000),
        fixed=20,
        low=5,
        high=100,
        description=MultilingualString(
            en="Minimum number of rows in a leaf.",
            es="Número mínimo de filas en una hoja.",
            pt="Número mínimo de linhas em uma folha.",
            de="Minimale Anzahl der Zeilen in einem Blatt.",
            zh="叶节点中的最少行数。",
        ),
        alias=MultilingualString(
            en="Min child samples",
            es="Mínimo de muestras por hoja",
            pt="Mínimo de amostras por folha",
            de="Minimale Stichproben pro Blatt",
            zh="叶节点最少样本数",
        ),
    )
    subsample: search_space(
        float_field(gt=0.0, le=1.0),
        fixed=1.0,
        low=0.5,
        high=1.0,
        description=MultilingualString(
            en=(
                "Fraction of rows sampled for each tree. It only has an effect "
                "when the subsample frequency is above 0."
            ),
            es=(
                "Fracción de filas muestreadas para cada árbol. Solo tiene efecto "
                "cuando la frecuencia de submuestreo es mayor que 0."
            ),
            pt=(
                "Fração de linhas amostradas para cada árvore. Só tem efeito "
                "quando a frequência de subamostragem é maior que 0."
            ),
            de=(
                "Anteil der Zeilen, der für jeden Baum gezogen wird. Wirkt nur, "
                "wenn die Stichprobenfrequenz größer als 0 ist."
            ),
            zh="每棵树抽样的行比例。仅当抽样频率大于 0 时生效。",
        ),
        alias=MultilingualString(
            en="Row subsample",
            es="Submuestreo de filas",
            pt="Subamostragem de linhas",
            de="Zeilenstichprobe",
            zh="行抽样比例",
        ),
    )
    subsample_freq: schema_field(
        int_field(ge=0, le=1000),
        placeholder=0,
        description=MultilingualString(
            en=(
                "Draw a new row subsample every this many rounds. 0 turns row "
                "subsampling off."
            ),
            es=(
                "Toma un nuevo submuestreo de filas cada esta cantidad de rondas. "
                "0 desactiva el submuestreo de filas."
            ),
            pt=(
                "Faz uma nova subamostragem de linhas a cada esta quantidade de "
                "rodadas. 0 desativa a subamostragem de linhas."
            ),
            de=(
                "Zieht alle so vielen Runden eine neue Zeilenstichprobe. 0 "
                "schaltet die Zeilenstichprobe ab."
            ),
            zh="每隔多少轮重新抽样一次行。0 表示关闭行抽样。",
        ),
        alias=MultilingualString(
            en="Subsample frequency",
            es="Frecuencia de submuestreo",
            pt="Frequência de subamostragem",
            de="Stichprobenfrequenz",
            zh="抽样频率",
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
        fixed=0.0,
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


class LightGBMEstimator(BoostedEstimator):
    """Silences LightGBM and trains it on the CPU.

    The LightGBM wheels on PyPI are built without the GPU and CUDA tree
    learners, so a GPU choice would fail to train.
    """

    def fixed_params(self) -> Dict[str, Any]:
        """Return the options that silence LightGBM and pick the CPU.

        Returns
        -------
        dict
            ``verbose`` set to -1 and ``device_type`` set to ``"cpu"``.
        """
        return {"verbose": -1, "device_type": "cpu"}


class LightGBMClassifier(
    TabularClassificationModel, SklearnLikeClassifier, LightGBMEstimator
):
    """LightGBM gradient boosted trees for tabular classification."""

    SCHEMA = LightGBMSchema
    DISPLAY_NAME = MultilingualString(
        en="LightGBM classifier",
        es="Clasificador LightGBM",
        pt="Classificador LightGBM",
        de="LightGBM Klassifikator",
        zh="LightGBM 分类器",
    )
    DESCRIPTION = MultilingualString(
        en="Fast gradient boosted trees from LightGBM that grow leaf by leaf.",
        es=(
            "Árboles con gradient boosting rápidos de LightGBM que crecen hoja "
            "por hoja."
        ),
        pt=(
            "Árvores com gradient boosting rápidas do LightGBM que crescem folha "
            "por folha."
        ),
        de=(
            "Schnelle Gradient Boosting Bäume von LightGBM, die Blatt für Blatt "
            "wachsen."
        ),
        zh="来自 LightGBM 的快速梯度提升树，按叶节点生长。",
    )
    COLOR = "#2E7D32"
    ICON = "Forest"

    def estimator_class(self) -> type:
        """Return the LightGBM classifier class.

        Returns
        -------
        type
            ``lightgbm.LGBMClassifier``.
        """
        from lightgbm import LGBMClassifier as _LGBMClassifier

        return _LGBMClassifier


class LightGBMRegression(RegressionModel, SklearnLikeModel, LightGBMEstimator):
    """LightGBM gradient boosted trees for regression."""

    SCHEMA = LightGBMSchema
    DISPLAY_NAME = MultilingualString(
        en="LightGBM regression",
        es="Regresión LightGBM",
        pt="Regressão LightGBM",
        de="LightGBM Regression",
        zh="LightGBM 回归",
    )
    DESCRIPTION = MultilingualString(
        en="Fast gradient boosted trees from LightGBM for numeric targets.",
        es=(
            "Árboles con gradient boosting rápidos de LightGBM para objetivos "
            "numéricos."
        ),
        pt="Árvores com gradient boosting rápidas do LightGBM para alvos numéricos.",
        de="Schnelle Gradient Boosting Bäume von LightGBM für numerische Zielwerte.",
        zh="来自 LightGBM 的快速梯度提升树，用于数值目标。",
    )
    COLOR = "#2E7D32"
    ICON = "Forest"

    def estimator_class(self) -> type:
        """Return the LightGBM regressor class.

        Returns
        -------
        type
            ``lightgbm.LGBMRegressor``.
        """
        from lightgbm import LGBMRegressor as _LGBMRegressor

        return _LGBMRegressor
