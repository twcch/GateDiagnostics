"""Frozen DLinear + LSTM-Transformer: gate per sample from volatility, start 0.5.

Needs the runs of Single-DLinear and Single-LSTMTransformer.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import MID, VolatilityGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"), fusion=VolatilityGate, init=MID)
