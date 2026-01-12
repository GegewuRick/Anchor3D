import torch
import torch.nn as nn


class EPHead(nn.Module):
    """Endpoint patching head.

    Input: (B, N, L, C) anchor-point features
    Output: (B, N, L, 2) start/end offsets per point.
    """

    def __init__(self, in_channels=64, hidden_dim=64, out_channels=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_channels))

    def forward(self, x):
        # x: (B, N, L, C)
        b, n, l, c = x.shape
        x = x.reshape(-1, c)
        out = self.net(x)
        return out.reshape(b, n, l, -1)

