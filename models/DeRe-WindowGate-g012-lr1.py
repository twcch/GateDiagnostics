"""DeReFusion branches: gate per sample from the window, exactly as published (DeReFusion gate v3)."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import LOW, WindowGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"),
                         fusion=WindowGate, init=LOW, even_start=False)
