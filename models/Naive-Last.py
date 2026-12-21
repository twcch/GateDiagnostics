"""Repeats the last observed value: the reference for prices and volatility.

The unused parameter only gives run.py something to optimise; one epoch is enough.
"""

import torch
import torch.nn as nn

SUPPORTED_TASKS = ("long_term_forecast",)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.unused = nn.Parameter(torch.zeros(1))

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return x_enc[:, -1:].repeat(1, self.pred_len, 1) + 0 * self.unused
