"""DeReFusion branches: additive gate f1 + g * f2, gate learning rate x100, start 1.0, i.e. from plain summation."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import ScalarGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"),
                         fusion=ScalarGate, form="additive", init=1.0, lr_mult=100)
