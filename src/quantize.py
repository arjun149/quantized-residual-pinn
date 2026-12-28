"""Small STE fake-quantization modules for QAT experiments."""

import torch
from torch import nn


class _FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, zero_point, qmin, qmax):
        q = torch.clamp(torch.round(x / scale + zero_point), qmin, qmax)
        return (q - zero_point) * scale

    @staticmethod
    def backward(ctx, grad_output):
        # Identity STE: pass gradients through the fake quantizer.
        return grad_output, None, None, None, None


class FakeQuantizer(nn.Module):
    """Per-tensor affine fake quantization with an identity STE backward."""

    def __init__(self, bits=8, symmetric=True, enabled=False, eps=1e-8):
        super().__init__()
        if not 2 <= bits <= 32:
            raise ValueError("bits must be in [2, 32]")
        self.bits = bits
        self.symmetric = symmetric
        self.enabled = enabled
        self.eps = eps

    def forward(self, x):
        if not self.enabled or self.bits >= 32:
            return x
        if self.symmetric:
            qmax = 2 ** (self.bits - 1) - 1
            scale = x.detach().abs().amax().clamp_min(self.eps) / qmax
            zero_point = x.new_zeros(())
            qmin = -qmax
        else:
            qmin, qmax = 0, 2**self.bits - 1
            x_min, x_max = x.detach().amin(), x.detach().amax()
            scale = ((x_max - x_min) / (qmax - qmin)).clamp_min(self.eps)
            zero_point = torch.clamp(torch.round(qmin - x_min / scale), qmin, qmax)
        return _FakeQuantSTE.apply(x, scale, zero_point, qmin, qmax)


class QuantLinear(nn.Module):
    """Linear layer that fake-quantizes weights and its output activations."""

    def __init__(self, in_features, out_features, bits=8, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.weight_quant = FakeQuantizer(bits, symmetric=True)
        self.act_quant = FakeQuantizer(bits, symmetric=False)

    def forward(self, x):
        weight = self.weight_quant(self.linear.weight)
        y = nn.functional.linear(x, weight, self.linear.bias)
        return self.act_quant(y)

