"""Frozen HAR + GRU: free linear weights, start at the average.

Needs the runs of Single-HAR and Single-GRU.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import LinearWeights

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("HAR", "GRU"), fusion=LinearWeights)
