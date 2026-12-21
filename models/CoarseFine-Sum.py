"""Coarse (block averages) + Fine (last 5 steps), trained together: plain summation."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("Coarse", "Fine"), fusion=Fixed, weights=(1.0, 1.0))
