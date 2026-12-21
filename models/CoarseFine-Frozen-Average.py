"""Frozen Coarse (block averages) + Fine (last 5 steps): equal-weight average.

Needs the runs of Single-Coarse and Single-Fine.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("Coarse", "Fine"), fusion=Fixed, weights=(0.5, 0.5))
