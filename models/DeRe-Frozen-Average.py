"""Frozen DLinear + LSTM-Transformer: equal-weight average.

Needs the runs of Single-DLinear and Single-LSTMTransformer.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"), fusion=Fixed, weights=(0.5, 0.5))
