"""Coarse (block averages) + Fine (last 5 steps): sequential residual.

Fine learns only what the frozen Coarse leaves over. Needs the run of Single-Coarse.
"""

from models.core.forecaster import FusionForecaster
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("Coarse", "Fine"), fusion=Fixed, residual_on_first=True, weights=(1.0, 1.0))
