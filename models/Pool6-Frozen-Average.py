"""All six branches frozen: equal-weight average, the reference for Pool6-Frozen-MoE.

Needs the runs of all six Single-* models.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer", "HAR", "GRU", "Coarse", "Fine"),
                         fusion=Fixed, weights=(1 / 6,) * 6)
