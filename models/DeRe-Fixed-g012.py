"""DeReFusion branches: gate fixed at 0.12, nothing to learn."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import LOW, Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"), fusion=Fixed, weights=(1 - LOW, LOW))
