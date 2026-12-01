from typing import Any, Dict

from DashAI.back.models.utils import DEVICE_TO_IDX


def gpu_index(label: Any) -> int:
    """Return the CUDA index a device label names.

    Parameters
    ----------
    label : Any
        A label of DashAI's device field, such as ``"CPU"`` or
        ``"GPU 0: ..."``; None means the CPU.

    Returns
    -------
    int
        The GPU index, or -1 for the CPU and for labels this machine does not
        know.
    """
    return DEVICE_TO_IDX.get(label or "CPU", -1)


class BoostedEstimator:
    """Builds the library estimator from the model's current attributes.

    It goes last in the bases of every model, so ``SklearnLikeModel.train``
    reaches ``fit`` and the DashAI ``predict`` runs before this one. The
    estimator is built in ``fit`` because the optimizer sets trial values as
    attributes and trains again.
    """

    NON_LIBRARY_FIELDS = ("device",)

    def __init__(self, **kwargs: Any) -> None:
        """Keep every hyperparameter as an attribute.

        Parameters
        ----------
        **kwargs : Any
            The schema values of the model.
        """
        for name, value in kwargs.items():
            setattr(self, name, value)
        self.estimator = None

    def estimator_class(self) -> type:
        """Return the library estimator class.

        Returns
        -------
        type
            The class ``fit`` instantiates.

        Raises
        ------
        NotImplementedError
            Always, each model names its own class.
        """
        raise NotImplementedError

    def library_params(self) -> Dict[str, Any]:
        """Return the schema values the library takes as they are.

        Returns
        -------
        dict
            Schema field name to its current attribute value, without the
            fields the library does not know.
        """
        return {
            name: getattr(self, name)
            for name in self.SCHEMA.model_fields
            if name not in self.NON_LIBRARY_FIELDS
        }

    def fixed_params(self) -> Dict[str, Any]:
        """Return library options the user never changes.

        Returns
        -------
        dict
            Extra keyword arguments for the library estimator.
        """
        return {}

    def device_params(self) -> Dict[str, Any]:
        """Return the library options that pick the device.

        Returns
        -------
        dict
            Keyword arguments derived from the ``device`` field.
        """
        return {}

    def estimator_params(self) -> Dict[str, Any]:
        """Return every keyword argument the library estimator receives.

        Returns
        -------
        dict
            The schema values, the fixed options and the device options.
        """
        return {
            **self.library_params(),
            **self.fixed_params(),
            **self.device_params(),
        }

    def fit(self, x: Any, y: Any) -> "BoostedEstimator":
        """Build a new library estimator and fit it.

        Parameters
        ----------
        x : Any
            Encoded feature matrix.
        y : Any
            Encoded target column.

        Returns
        -------
        BoostedEstimator
            The model itself.
        """
        import numpy as np

        self.estimator = self.estimator_class()(**self.estimator_params())
        self.estimator.fit(np.asarray(x, dtype=float), np.asarray(y))
        return self

    def predict(self, x: Any) -> Any:
        """Predict with the fitted library estimator.

        Parameters
        ----------
        x : Any
            Encoded feature matrix.

        Returns
        -------
        Any
            The library predictions.
        """
        import numpy as np

        return self.estimator.predict(np.asarray(x, dtype=float))

    def predict_proba(self, x: Any) -> Any:
        """Return class probabilities from the fitted library estimator.

        Parameters
        ----------
        x : Any
            Encoded feature matrix.

        Returns
        -------
        Any
            One row per sample, one column per class.
        """
        import numpy as np

        return self.estimator.predict_proba(np.asarray(x, dtype=float))

    def __sklearn_is_fitted__(self) -> bool:
        """Tell scikit-learn helpers whether the model was fitted.

        Returns
        -------
        bool
            True once ``fit`` built the library estimator.
        """
        return self.estimator is not None
