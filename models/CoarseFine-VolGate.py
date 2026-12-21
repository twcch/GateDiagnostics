"""Coarse (block averages) + Fine (last 5 steps), trained together: gate per sample from volatility, start 0.5."""

from models.core.forecaster import FusionForecaster
from models.core.fusions import MID, VolatilityGate

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("Coarse", "Fine"), fusion=VolatilityGate, init=MID)
