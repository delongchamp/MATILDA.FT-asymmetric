"""Periodic 3D networks and a grid-aligned patch evaluator for HS192 research."""

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


class PeriodicConv(nn.Conv3d):
    def forward(self, values):
        return super().forward(F.pad(values, (1, 1, 1, 1, 1, 1), mode="circular"))


def block(in_channels, out_channels):
    return nn.Sequential(PeriodicConv(in_channels, out_channels, 3), nn.SiLU(),
                         PeriodicConv(out_channels, out_channels, 3), nn.SiLU())


class PeriodicUNet(nn.Module):
    alignment = 4
    halo = 24

    def __init__(self, in_channels, out_channels, width, additive=False):
        super().__init__()
        self.additive = additive
        self.input = block(in_channels, width)
        self.encoder = block(width, 2 * width)
        self.bottleneck = block(2 * width, 4 * width)
        self.dec_deep = block(2 * width if additive else 6 * width, 2 * width)
        self.dec_shallow = block(width if additive else 3 * width, width)
        if additive:
            self.deep_projection = nn.Conv3d(4 * width, 2 * width, 1)
            self.shallow_projection = nn.Conv3d(2 * width, width, 1)
        self.output = nn.Conv3d(width, out_channels, 1)

    def forward(self, values):
        shallow = self.input(values)
        deep = self.encoder(F.avg_pool3d(shallow, 2))
        latent = self.bottleneck(F.avg_pool3d(deep, 2))
        if self.additive:
            latent = self.deep_projection(latent)
        up = F.interpolate(latent, scale_factor=2, mode="nearest")
        del latent
        up = self.dec_deep(up + deep if self.additive else torch.cat((deep, up), dim=1))
        del deep
        if self.additive:
            up = self.shallow_projection(up)
        up = F.interpolate(up, scale_factor=2, mode="nearest")
        return self.output(self.dec_shallow(up + shallow if self.additive else torch.cat((shallow, up), dim=1)))


class SharedDensity(nn.Module):
    """Use the same propagator surrogate for both 40-site homopolymers."""

    def __init__(self, width, additive):
        super().__init__()
        self.network = PeriodicUNet(4, 2, width, additive)

    def forward(self, values):
        mask = values[:, 4:5]
        ps = self.network(torch.cat((values[:, :2], mask, values[:, 5:6]), dim=1))
        pmma = self.network(torch.cat((values[:, 2:4], mask, values[:, 6:7]), dim=1))
        return torch.cat((ps, pmma), dim=1)


def tiled(model, values, core):
    if not core:
        return model(values)
    shape = values.shape[-3:]
    if core % model.alignment or any(length % model.alignment for length in shape):
        raise ValueError("Input and core edges must align with both pooling levels")
    halo = model.halo
    output = values.new_empty((values.shape[0], model.output.out_channels, *shape))
    dimension_starts = [range(0, length, core) for length in shape]
    for starts in product(*dimension_starts):
        sizes = tuple(min(core, length - start) for length, start in zip(shape, starts, strict=True))
        indices = [torch.arange(start - halo, start + width + halo, device=values.device) % length
                   for length, start, width in zip(shape, starts, sizes, strict=True)]
        x, y, z = torch.meshgrid(*indices, indexing="ij")
        data = values[:, :, x, y, z]
        tile = model(data)
        destination = tuple(slice(start, start + width) for start, width in zip(starts, sizes, strict=True))
        central = tuple(slice(halo, halo + width) for width in sizes)
        output[(slice(None), slice(None), *destination)] = tile[(slice(None), slice(None), *central)]
    return output


def enforce_mobile_inventory(fields, totals):
    """Normalize each complex species integral while preserving local closure as a diagnostic."""
    shape = fields.shape
    pairs = fields.float().reshape(shape[0], shape[1] // 2, 2, *shape[2:])
    mean = pairs.mean(dim=(3, 4, 5), keepdim=True)
    real, imag = mean.unbind(2)
    correction = totals[:, :, None, None, None] / (real.square() + imag.square()).clamp_min(1e-12)
    a, b = pairs.unbind(2)
    corrected = torch.stack((correction * (a * real + b * imag), correction * (b * real - a * imag)), dim=2)
    return corrected.reshape(shape)
