"""Compact fixed-grid cubic B-spline KAN, implemented in PyTorch.

Each edge learns SiLU(x)*w + sum_k c_k B_k(x). Basis evaluation is
shared across output units, following the efficient-KAN formulation.
This is an independent implementation, not the pykan package/TabKAN.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class KANLinear(nn.Module):
    def __init__(self, n_in, n_out, grid_size=8, degree=3):
        super().__init__()
        self.degree = degree
        knots = torch.arange(-degree, grid_size + degree + 1).float()
        self.register_buffer('knots', -1 + knots * (2 / grid_size))
        self.base = nn.Parameter(torch.empty(n_out, n_in))
        self.coeff = nn.Parameter(torch.empty(n_out, n_in, grid_size + degree))
        self.bias = nn.Parameter(torch.zeros(n_out))
        nn.init.kaiming_uniform_(self.base, a=math.sqrt(5))
        nn.init.normal_(self.coeff, std=0.02 / math.sqrt(n_in))

    def basis(self, x):
        x = x.unsqueeze(-1)
        t = self.knots
        b = ((x >= t[:-1]) & (x < t[1:])).to(x.dtype)
        for k in range(1, self.degree + 1):
            b = ((x - t[:-(k+1)]) / (t[k:-1] - t[:-(k+1)]) * b[..., :-1]
                 + (t[k+1:] - x) / (t[k+1:] - t[1:-k]) * b[..., 1:])
        return b

    def forward(self, x):
        b = self.basis(x).flatten(1)
        return F.linear(F.silu(x), self.base, self.bias) + F.linear(b, self.coeff.flatten(1))


class HanoiKAN(nn.Module):
    def __init__(self, n_numeric, category_sizes, hidden=(32, 16), grid_size=8):
        super().__init__()
        dims = [min(8, max(2, math.ceil(math.sqrt(n)))) for n in category_sizes]
        self.embeddings = nn.ModuleList([nn.Embedding(n, d, padding_idx=0) for n, d in zip(category_sizes, dims)])
        widths = [n_numeric + sum(dims), *hidden, 1]
        self.layers = nn.ModuleList([KANLinear(a, b, grid_size) for a, b in zip(widths, widths[1:])])

    def represent(self, numeric, categorical):
        parts = [numeric] + [torch.tanh(e(categorical[:, i])) for i, e in enumerate(self.embeddings)]
        x = torch.cat(parts, dim=1)
        for layer in list(self.layers)[:-1]:
            x = torch.tanh(layer(x))
        return x

    def forward(self, numeric, categorical):
        return self.layers[-1](self.represent(numeric, categorical)).squeeze(-1)

    def regularization(self):
        return sum(layer.coeff.abs().mean() for layer in self.layers)
