"""Frozen HAR + GRU: one gate per channel, start 0.5.

Needs the runs of Single-HAR and Single-GRU.
"""

from models.core.forecaster import FrozenFusion
from models.core.fusions import MID, ScalarGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FrozenFusion):
    def __init__(self, configs):
        super().__init__(configs, branches=("HAR", "GRU"), fusion=ScalarGate, form="convex", init=MID)
