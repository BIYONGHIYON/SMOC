"""Sensor table, MTF kernels and the Wald (reduced-resolution) degradation used by SMOC.

MS GNyq values follow DLPan-Toolbox ``genMTF.m`` (QB, WV3, WV2; GF2 is not listed there, so the toolbox default 0.3 is used).
PAN GNyq values follow DLPan-Toolbox ``MTF_PAN.m`` (QB 0.15, WV3 0.14, WV2 0.11; GF2 uses the toolbox default 0.15).
For PanCollection, ``decimate(MTF_MS(GT))`` at phase 2 reproduces the provided MS images.
"""
import numpy as np
import torch
from torch.nn import functional as F

from .resampling import interp23tap

SENSORS = {
    'QB': dict(bands=4, max_value=2047., ms_gnyq=[0.34, 0.32, 0.30, 0.22], pan_gnyq=0.15, folder='QuickBird', tag='qb', rgb=[2, 1, 0]),
    'GF2': dict(bands=4, max_value=1023., ms_gnyq=[0.3] * 4, pan_gnyq=0.15, folder='Gaofen 2', tag='gf2', rgb=[2, 1, 0]),
    'WV3': dict(bands=8, max_value=2047., ms_gnyq=[0.325, 0.355, 0.360, 0.350, 0.365, 0.360, 0.335, 0.315], pan_gnyq=0.14,
                folder='WorldView 3', tag='wv3', rgb=[4, 2, 1]),
    'WV2': dict(bands=8, max_value=2047., ms_gnyq=[0.35] * 7 + [0.27], pan_gnyq=0.11, folder='WorldView 2', tag='wv2', rgb=[4, 2, 1]),
}
TRAIN_SENSORS = ('QB', 'GF2', 'WV3')
PHASE = 2        # decimation phase of the x4 Wald protocol in PanCollection
KERNEL_SIZE = 41
RATIO = 4


def data_files(sensor):
    """Relative paths of the PanCollection H5 files of a sensor (train / val / reduced-resolution test / full-resolution test)."""
    s = SENSORS[sensor]; d, t = s['folder'], s['tag']
    return {'train': f'{d}/Training Dataset/train_{t}.h5', 'val': f'{d}/Training Dataset/valid_{t}.h5',
            'RR': f'{d}/Testing Dataset (ReducedData, H5 Format)/test_{t}_multiExm1.h5',
            'FR': f'{d}/Testing Dataset (FullData, H5 Format)/test_{t}_OrigScale_multiExm1.h5'}


def gen_mtf(gain, ratio, size=KERNEL_SIZE):
    """Gaussian MTF-matched filter with Nyquist gain ``gain`` (DLPan-Toolbox genMTF / fwind1 construction, Kaiser window)."""
    coordinate = np.arange(size) - (size - 1) / 2
    y, x = np.meshgrid(coordinate, coordinate, indexing='ij')
    window = np.interp(np.sqrt(x * x + y * y), np.arange(size // 2 + 1), np.kaiser(size, 0.5)[size // 2:], right=0.0)
    alpha = np.sqrt(((size - 1) / (2 * ratio)) ** 2 / (-2 * np.log(gain)))
    desired = np.exp(-(x * x + y * y) / (2 * alpha * alpha))
    desired[desired < np.finfo(desired.dtype).eps * desired.max()] = 0
    desired /= desired.max()
    return np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(desired))) * window)


def blur_replicate(x, kernel):
    """Depthwise 2-D cross-correlation with replicated borders."""
    pad = kernel.shape[-1] // 2
    rows = torch.arange(-pad, x.shape[-2] + pad, device=x.device).clamp(0, x.shape[-2] - 1)
    cols = torch.arange(-pad, x.shape[-1] + pad, device=x.device).clamp(0, x.shape[-1] - 1)
    return F.conv2d(x.index_select(-2, rows).index_select(-1, cols), kernel.to(x.dtype), groups=x.shape[1])


class Wald:
    """x4 degradation of a sensor: MS = decimate(MTF_MS(x)), PAN = decimate(MTF_PAN(pan)), both at phase 2."""

    def __init__(self, sensor, device='cpu'):
        s = SENSORS[sensor]; self.sensor, self.max_value = sensor, s['max_value']
        self.ms_kernel = torch.from_numpy(np.stack([gen_mtf(g, 4) for g in s['ms_gnyq']])[:, None]).to(device).double()
        self.pan_kernel = torch.from_numpy(gen_mtf(s['pan_gnyq'], 4)[None, None]).to(device).double()

    def ms(self, x): return blur_replicate(x, self.ms_kernel)[..., PHASE::4, PHASE::4]

    def pan(self, x): return blur_replicate(x, self.pan_kernel)[..., PHASE::4, PHASE::4]


class CoarsePairs:
    """2x coarser training pairs for scale-mixed training, built from normalized training patches.

    GT' and PAN' are the GT and PAN blurred with the sensor MTF at ratio 2 and decimated by 2 (phase 1); MS' is the x4 Wald
    degradation of GT'; LMS' is MS' interpolated with the 23-tap interpolator.
    """

    def __init__(self, sensor, device='cpu'):
        s = SENSORS[sensor]
        self.ms_kernel = torch.from_numpy(np.stack([gen_mtf(g, 2) for g in s['ms_gnyq']])[:, None]).to(device)
        self.pan_kernel = torch.from_numpy(gen_mtf(s['pan_gnyq'], 2)[None, None]).to(device)
        self.wald = Wald(sensor, device)

    @staticmethod
    def _blur_down(x, kernel):
        return blur_replicate(x, kernel)[..., 1::2, 1::2]

    @torch.no_grad()
    def __call__(self, pan, gt):
        """pan (N,1,H,W), gt (N,C,H,W), normalized -> (pan', lms', ms', gt') float32 at H/2 (MS' at H/8)."""
        pan, gt = pan.double(), gt.double()
        gt2 = self._blur_down(gt, self.ms_kernel); pan2 = self._blur_down(pan, self.pan_kernel)
        ms2 = self.wald.ms(gt2)
        lms2 = interp23tap(ms2.float()).double()
        return tuple(t.float().contiguous() for t in (pan2, lms2, ms2, gt2))
