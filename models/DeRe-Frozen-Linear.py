"""Frozen DLinear + LSTM-Transformer: free linear weights, start at the average.

Needs the runs of Single-DLinear and Single-LSTMTransformer.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import LinearWeights

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer"), fusion=LinearWeights)
