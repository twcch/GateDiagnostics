"""Frozen HAR + GRU: equal-weight average.

Needs the runs of Single-HAR and Single-GRU.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("HAR", "GRU"), fusion=Fixed, weights=(0.5, 0.5))
