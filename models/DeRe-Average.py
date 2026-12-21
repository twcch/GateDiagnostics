"""DeReFusion branches: equal-weight average, i.e. a gate fixed at 0.5."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"), fusion=Fixed, weights=(0.5, 0.5))
