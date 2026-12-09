"""The two training-free corrections of SMOC. Both work with any network called as ``net(pan, lms, ms)``.

1. Band-ratio calibration (``BandRatioCalibration``), for a sensor the network was not trained on:
       r_train[b] = sum(LMS_b) / sum(PAN) over the training inputs of the training sensor (``reference_stats/<sensor>.json``)
       t[b]       = r_train[b] * mean(PAN) / mean(LMS_b) of the input scene
   The network sees (PAN, t*LMS, t*MS); its output is divided by t. No reference image is used and no weight changes.

2. Observation-consistent projection (``ObservationProjection``), on every output:
       Y_hat = Y + D^T (D D^T)^-1 (MS - D Y)
   D is the x4 Wald degradation of the *target* sensor (MTF blur + decimation at phase 2). The linear system is solved by conjugate
   gradients on the interior MS grid (a 5-pixel MS border is excluded), at most 10 iterations, relative tolerance 1e-8, float64;
   D^T is applied with an FFT. After the projection, D Y_hat equals the input MS on the interior grid.

Order on an unseen sensor: calibrate -> network -> restore brightness -> project with the ORIGINAL MS (``correct``).
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .sensors import PHASE, RATIO, Wald

REFERENCE_DIR = Path(__file__).resolve().parents[1] / 'reference_stats'
OBS_MARGIN = 5
PROJECTION_ITERATIONS = 10


def reference_ratio(sensor, path=None):
    """Training-set band/PAN ratios r_train of a training sensor."""
    p = Path(path) if path else REFERENCE_DIR / f'{sensor}.json'
    return json.loads(p.read_text(encoding='utf8'))['ratio_of_means']


class BandRatioCalibration(torch.nn.Module):
    """Wrap ``net`` (trained on ``train_sensor``) for inputs of another sensor. Inputs/outputs normalized by the target max DN."""

    def __init__(self, net, train_sensor, ratio=None):
        super().__init__(); self.net = net
        self.register_buffer('r_train', torch.tensor(ratio or reference_ratio(train_sensor), dtype=torch.float64), persistent=False)

    def scale(self, pan, lms):
        return self.r_train.to(pan.device)[None] * pan.double().mean((1, 2, 3))[:, None] / lms.double().mean((2, 3))

    def forward(self, pan, lms, ms):
        t = self.scale(pan, lms)[..., None, None].to(lms.dtype)
        return self.net(pan, lms * t, ms * t) / t


def _fft_size(n):
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0: m //= p
        if m == 1: return n
        n += 1


class Projector:
    """Observation-consistency projection for one target sensor: (y, ms) float64 -> (projected y, CG iterations)."""

    def __init__(self, sensor, device='cpu', margin=OBS_MARGIN, tol=1e-8, max_iter=PROJECTION_ITERATIONS):
        k = Wald(sensor, 'cpu').ms_kernel.double()  # (B, 1, 41, 41)
        half = k.shape[-1] // 2; self.start = PHASE - half + RATIO * margin
        if self.start < 0: raise ValueError('margin too small for the kernel')
        # D D^T on the interior grid = convolution with the stride-4 samples of the kernel autocorrelation
        R = F.conv2d(F.pad(k.transpose(0, 1), (2 * half,) * 4), k, groups=k.shape[0]).transpose(0, 1)
        self.k, self.g = k.to(device), R[..., ::RATIO, ::RATIO].contiguous().to(device)
        self.gpad, self.margin, self.tol, self.max_iter, self.device = self.g.shape[-1] // 2, margin, tol, max_iter, torch.device(device)
        self.spectra = {}

    def D(self, y):
        lh, lw = y.shape[-2] // RATIO - 2 * self.margin, y.shape[-1] // RATIO - 2 * self.margin
        return F.conv2d(y[..., self.start:, self.start:], self.k, stride=RATIO, groups=y.shape[1])[..., :lh, :lw]

    def Dt(self, lam, shape):
        H, W = shape[-2:]; kh, kw = self.k.shape[-2:]; sh, sw = _fft_size(H + kh - 1), _fft_size(W + kw - 1)
        up = torch.zeros(lam.shape[:2] + (H, W), dtype=lam.dtype, device=lam.device)
        up[..., self.start:self.start + RATIO * lam.shape[-2]:RATIO, self.start:self.start + RATIO * lam.shape[-1]:RATIO] = lam
        key = (sh, sw, str(lam.device), lam.dtype)
        if key not in self.spectra: self.spectra[key] = torch.fft.rfft2(self.k[:, 0].to(lam.dtype), s=(sh, sw))[None]
        return torch.fft.irfft2(torch.fft.rfft2(up, s=(sh, sw)) * self.spectra[key], s=(sh, sw))[..., :H, :W]

    def A(self, p): return F.conv2d(p, self.g, padding=self.gpad, groups=p.shape[1])

    def __call__(self, y, ms):
        m = self.margin; b = ms[..., m:ms.shape[-2] - m, m:ms.shape[-1] - m] - self.D(y)
        lam = torch.zeros_like(b); r = b.clone(); p = r.clone()
        rs = (r * r).sum((-2, -1), keepdim=True); b2 = rs.clamp_min(1e-30); it = 0
        for it in range(1, self.max_iter + 1):
            Ap = self.A(p); alpha = rs / (p * Ap).sum((-2, -1), keepdim=True).clamp_min(1e-30)
            lam = lam + alpha * p; r = r - alpha * Ap; rs_new = (r * r).sum((-2, -1), keepdim=True)
            if bool(((rs_new / b2).sqrt() < self.tol).all()): break
            p = r + (rs_new / rs) * p; rs = rs_new
        return y + self.Dt(lam, y.shape), it


class ObservationProjection(torch.nn.Module):
    """Wrap ``net``: its output is projected so that the target-sensor degradation of the result equals the input MS (float64 out)."""

    def __init__(self, net, target_sensor, max_iter=PROJECTION_ITERATIONS):
        super().__init__(); self.net, self.sensor, self.max_iter = net, target_sensor, max_iter; self.projector = None

    def forward(self, pan, lms, ms):
        y = self.net(pan, lms, ms)
        with torch.autocast(device_type=ms.device.type, enabled=False):
            if self.projector is None or self.projector.device != ms.device:
                self.projector = Projector(self.sensor, ms.device, max_iter=self.max_iter)
            out, _ = self.projector(y.double(), ms.double())
        return out


def correct(net, train_sensor, target_sensor, calibrate=True, project=True):
    """Apply the corrections in the published order. Calibration is used only when target_sensor != train_sensor."""
    if calibrate and target_sensor != train_sensor: net = BandRatioCalibration(net, train_sensor)
    if project: net = ObservationProjection(net, target_sensor)
    return net
