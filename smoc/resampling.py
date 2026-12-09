"""Fixed (non-learned) resampling operators that match the PanCollection data grid.

* ``interp23tap`` / ``Interp23``: the DLPan-Toolbox 23-tap polynomial interpolator (periodic border, toolbox insertion phases).
* ``Up23``: one x2 stage of that interpolator.
* ``MTFDown``: sensor MTF blur followed by decimation, used inside SMOC instead of bilinear down-sampling.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HALF_23TAP = [.5, .305334091185, 0, -.072698593239, 0, .021809577942, 0, -.005192756653, 0, .000807762146, 0, -.000060081482]


def interp23tap(image, ratio=4):
    """23-tap interpolation of an NCHW tensor by a power-of-two ``ratio`` (float32, autocast disabled)."""
    if image.ndim != 4 or ratio < 1 or ratio & (ratio - 1):
        raise ValueError('Expected NCHW input and power-of-two interpolation ratio')
    with torch.autocast(image.device.type, enabled=False):
        image = image.float()
        kernel = image.new_tensor(HALF_23TAP[:0:-1] + HALF_23TAP) * 2
        channels = image.shape[1]
        vertical = kernel.view(1, 1, 23, 1).expand(channels, 1, 23, 1).contiguous()
        horizontal = kernel.view(1, 1, 1, 23).expand(channels, 1, 1, 23).contiguous()
        for stage in range(int(math.log2(ratio))):
            n, c, h, w = image.shape
            up = image.new_zeros(n, c, h * 2, w * 2)
            offset = 1 if stage == 0 else 0
            up[:, :, offset::2, offset::2] = image
            rows = torch.arange(-11, h * 2 + 11, device=image.device) % (h * 2)
            cols = torch.arange(-11, w * 2 + 11, device=image.device) % (w * 2)
            image = F.conv2d(up.index_select(2, rows), vertical, groups=c)
            image = F.conv2d(image.index_select(3, cols), horizontal, groups=c)
    return image


class Interp23(nn.Module):
    def __init__(self, ratio):
        super().__init__(); self.ratio = ratio

    def forward(self, x): return interp23tap(x, self.ratio)


class Up23(nn.Module):
    """One x2 stage of the 23-tap interpolation with zero insertion at ``offset``. Up23(0)(Up23(1)(x)) == interp23tap(x, 4)."""

    def __init__(self, offset):
        super().__init__(); self.offset = offset
        self.register_buffer('k', torch.tensor(HALF_23TAP[:0:-1] + HALF_23TAP, dtype=torch.float32) * 2, persistent=False)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            dt = x.dtype; x = x.float(); n, c, h, w = x.shape; k = self.k.to(x.device)
            up = x.new_zeros(n, c, 2 * h, 2 * w); up[:, :, self.offset::2, self.offset::2] = x
            rows = torch.arange(-11, 2 * h + 11, device=x.device) % (2 * h); cols = torch.arange(-11, 2 * w + 11, device=x.device) % (2 * w)
            y = F.conv2d(up.index_select(2, rows), k.view(1, 1, 23, 1).expand(c, 1, 23, 1).contiguous(), groups=c)
            y = F.conv2d(y.index_select(3, cols), k.view(1, 1, 1, 23).expand(c, 1, 1, 23).contiguous(), groups=c)
            return y.to(dt)


def _blur_rep(x, k):
    p = k.shape[-1] // 2; h, w = x.shape[-2:]
    rows = torch.arange(-p, h + p, device=x.device).clamp(0, h - 1); cols = torch.arange(-p, w + p, device=x.device).clamp(0, w - 1)
    return F.conv2d(x.index_select(-2, rows).index_select(-1, cols), k, groups=x.shape[1])


class MTFDown(nn.Module):
    """Sensor MTF blur (41x41 kernel at ``ratio``) + decimation by ``ratio`` at ``phase``.

    A 1-channel input is treated as PAN (PAN GNyq); an input with the sensor's band count as MS-like (per-band MS GNyq).
    The kernels are non-persistent buffers, so they are not part of the state dict.
    """

    def __init__(self, sensor, ratio, phase):
        super().__init__()
        from .sensors import SENSORS, gen_mtf  # local import: sensors imports this module
        s = SENSORS[sensor]; self.sensor, self.ratio, self.phase = sensor, ratio, phase
        self.register_buffer('kp', torch.from_numpy(gen_mtf(s['pan_gnyq'], ratio)).float()[None, None], persistent=False)
        self.register_buffer('km', torch.from_numpy(np.stack([gen_mtf(g, ratio) for g in s['ms_gnyq']])).float()[:, None], persistent=False)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            dt = x.dtype; x = x.float(); c = x.shape[1]
            if c == 1: k = self.kp
            elif c == self.km.shape[0]: k = self.km
            else: raise ValueError(f'MTFDown({self.sensor}): {c} channels')
            return _blur_rep(x, k.to(x.device))[..., self.phase::self.ratio, self.phase::self.ratio].to(dt)
