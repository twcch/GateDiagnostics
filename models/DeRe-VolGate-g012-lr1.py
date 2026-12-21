"""DeReFusion branches: gate per sample from volatility, exactly as published (DeReFusion gate v1)."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import LOW, VolatilityGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"),
                         fusion=VolatilityGate, init=LOW, even_start=False)
