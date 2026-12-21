"""All six branches frozen: softmax router per sample and forecast step.

Needs the runs of all six Single-* models.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import MoERouter

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("DLinear", "LSTMTransformer", "HAR", "GRU", "Coarse", "Fine"),
                         fusion=MoERouter)
