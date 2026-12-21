"""LSTMTransformer alone. Also the first stage of every Frozen and Residual model that uses it."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("LSTMTransformer",), fusion=Fixed, weights=(1.0,))
