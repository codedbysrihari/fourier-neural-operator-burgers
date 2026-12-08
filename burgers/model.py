"""Two spectral layers learn a mean-preserving update on the periodic grid."""
import torch
from torch import nn

from .solver import HORIZON

WIDTH, MODES = 12, 10


class FourierLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Linear(WIDTH, WIDTH)
        self.real = nn.Parameter(torch.randn(MODES, WIDTH, WIDTH) * .08)
        self.imag = nn.Parameter(torch.randn(MODES, WIDTH, WIDTH) * .08)

    def forward(self, h):
        spectrum = torch.fft.rfft(h, dim=1)
        mixed = torch.zeros_like(spectrum)
        mixed[:, :MODES] = torch.einsum('bmi,mio->bmo', spectrum[:, :MODES], torch.complex(self.real, self.imag))
        return torch.tanh(self.local(h) + torch.fft.irfft(mixed, n=h.shape[1], dim=1))


class WaveOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift = nn.Linear(1, WIDTH)
        self.layers = nn.Sequential(FourierLayer(), FourierLayer())
        self.project = nn.Linear(WIDTH, 1)

    def forward(self, u):
        increment = self.project(self.layers(self.lift(u.unsqueeze(-1)))).squeeze(-1)
        return u + HORIZON * (increment - increment.mean(1, keepdim=True))
