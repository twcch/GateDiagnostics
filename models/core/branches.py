"""Forecasting branches. Each maps a RevIN-normalised window [B, L, C] to a forecast [B, H, C]."""

import torch
import torch.nn as nn

from layers.Autoformer_EncDec import series_decomp


class DLinear(nn.Module):
    """One linear map for the seasonal part and one for the trend (base branch of DeReFusion)."""

    def __init__(self, configs):
        super().__init__()
        self.decomp = series_decomp(configs.moving_avg)
        self.linear_seasonal = nn.Linear(configs.seq_len, configs.pred_len)
        self.linear_trend = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        seasonal, trend = self.decomp(x)
        out = self.linear_seasonal(seasonal.transpose(1, 2)) + self.linear_trend(trend.transpose(1, 2))
        return out.transpose(1, 2)


class LSTMTransformer(nn.Module):
    """LSTM followed by one Transformer encoder layer (residual branch of DeReFusion).

    Heads, feed-forward width and dropout are fixed to the published values; only d_model is read
    from the command line (32 in the paper, while run.py defaults to 512).
    """

    def __init__(self, configs):
        super().__init__()
        d_model = configs.d_model
        self.feature_proj = nn.Linear(configs.enc_in, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        layer = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=4 * d_model, dropout=0.3,
                                           batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.time_proj = nn.Linear(configs.seq_len, configs.pred_len)
        self.channel_proj = nn.Linear(d_model, configs.enc_in)

    def forward(self, x):
        hidden = self.transformer(self.lstm(self.feature_proj(x))[0])
        return self.channel_proj(self.time_proj(hidden.transpose(1, 2)).transpose(1, 2))


class HAR(nn.Module):
    """Heterogeneous autoregression: last value, 5-step mean and 22-step mean, then one linear map."""

    lags = (1, 5, 22)

    def __init__(self, configs):
        super().__init__()
        if configs.seq_len < max(self.lags):
            raise ValueError(f"HAR needs seq_len >= {max(self.lags)}, got {configs.seq_len}")
        self.linear = nn.Linear(len(self.lags), configs.pred_len)

    def forward(self, x):
        means = torch.stack([x[:, -k:].mean(dim=1) for k in self.lags], dim=-1)  # [B, C, 3]
        return self.linear(means).transpose(1, 2)


class GRU(nn.Module):
    """One GRU layer read at the last step."""

    def __init__(self, configs):
        super().__init__()
        self.pred_len, self.channels = configs.pred_len, configs.enc_in
        self.gru = nn.GRU(configs.enc_in, configs.d_model, batch_first=True)
        self.head = nn.Linear(configs.d_model, configs.pred_len * configs.enc_in)

    def forward(self, x):
        hidden = self.gru(x)[1][-1]
        return self.head(hidden).reshape(-1, self.pred_len, self.channels)


class Coarse(nn.Module):
    """Linear map of 8 block averages over the whole window: stable, cannot single out recent steps."""

    blocks = 8

    def __init__(self, configs):
        super().__init__()
        if configs.seq_len < self.blocks:
            raise ValueError(f"Coarse needs seq_len >= {self.blocks}, got {configs.seq_len}")
        size = configs.seq_len // self.blocks
        self.used = size * self.blocks  # drops the oldest remainder
        self.pool = nn.AvgPool1d(size)
        self.linear = nn.Linear(self.blocks, configs.pred_len)

    def forward(self, x):
        return self.linear(self.pool(x[:, -self.used:].transpose(1, 2))).transpose(1, 2)


class Fine(nn.Module):
    """Linear map of the last 5 steps: reacts at once, sees no older history."""

    steps = 5

    def __init__(self, configs):
        super().__init__()
        if configs.seq_len < self.steps:
            raise ValueError(f"Fine needs seq_len >= {self.steps}, got {configs.seq_len}")
        self.linear = nn.Linear(self.steps, configs.pred_len)

    def forward(self, x):
        return self.linear(x[:, -self.steps:].transpose(1, 2)).transpose(1, 2)


BRANCHES = {branch.__name__: branch for branch in (DLinear, LSTMTransformer, HAR, GRU, Coarse, Fine)}
