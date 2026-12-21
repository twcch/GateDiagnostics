"""Frozen Coarse (block averages) + Fine (last 5 steps): gate per sample from the window, start 0.5.

Needs the runs of Single-Coarse and Single-Fine.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import MID, WindowGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("Coarse", "Fine"), fusion=WindowGate, init=MID)
