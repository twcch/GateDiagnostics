"""DeReFusion branches: one gate per channel, start 0.88, gate learning rate x100."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import HIGH, ScalarGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"),
                         fusion=ScalarGate, form="convex", init=HIGH, lr_mult=100)
