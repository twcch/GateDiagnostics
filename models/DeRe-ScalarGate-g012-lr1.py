"""DeReFusion branches: one gate per channel, start 0.12, gate learning rate x1 (DeReFusion gate v2)."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import LOW, ScalarGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"),
                         fusion=ScalarGate, form="convex", init=LOW, lr_mult=1)
