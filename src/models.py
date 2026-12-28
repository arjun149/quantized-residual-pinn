"""Residual MLP PINN with optional fake quantization in hidden layers."""

import torch
from torch import nn
from .quantize import FakeQuantizer, QuantLinear


class ResBlock(nn.Module):
    def __init__(self, hidden_dim, bits=8):
        super().__init__()
        self.fc1 = QuantLinear(hidden_dim, hidden_dim, bits)
        self.fc2 = QuantLinear(hidden_dim, hidden_dim, bits)
        self.act = nn.Tanh()

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(x)))


class ResidualPINN(nn.Module):
    """Map (x,t) coordinates to u(x,t); coordinates and output stay FP32."""

    def __init__(self, hidden_dim=64, num_blocks=3, bits=8):
        super().__init__()
        self.in_proj = nn.Linear(2, hidden_dim)
        self.act = nn.Tanh()
        self.blocks = nn.ModuleList(ResBlock(hidden_dim, bits) for _ in range(num_blocks))
        self.out_proj = nn.Linear(hidden_dim, 1)

    def forward(self, x, t):
        h = self.act(self.in_proj(torch.cat((x, t), dim=-1)))
        for block in self.blocks:
            h = block(h)
        return self.out_proj(h)

    def set_quantization(self, enabled, bits=None):
        for module in self.modules():
            if isinstance(module, FakeQuantizer):
                module.enabled = enabled
                if bits is not None:
                    module.bits = bits

