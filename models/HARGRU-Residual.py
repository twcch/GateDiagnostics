"""HAR + GRU: sequential residual.

GRU learns only what the frozen HAR leaves over. Needs the run of Single-HAR.
"""

from models.core.forecaster import FusionForecaster
from models.core.fusions import Fixed

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(FusionForecaster):
    def __init__(self, configs):
        super().__init__(configs, branches=("HAR", "GRU"), fusion=Fixed, residual_on_first=True, weights=(1.0, 1.0))
