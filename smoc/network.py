"""SMOC network: SSA-MRN with a half-resolution parallel branch (W2), sensor-matched internal resampling and factorized convolutions.

The SSA-MRN layers come unmodified from the authors' ``network.py`` (git submodule ``third_party/SSA-MRN``, commit a4ca40e). This file
only (1) supplies the low-resolution MS input that the official ``forward`` expects but does not receive, (2) adds the W2 branch,
(3) replaces the fixed internal resampling and (4) defines the factorized structure that the released weights use.

Structure of the released model (``build_smoc``):
  * SSA-MRN core with K = 4 (the value hard-coded in the official code).
  * Backbone = original residual backbone + W2 branch: Conv2d(64,128,2,stride 2) -> 8 residual blocks at 128 channels ->
    ConvTranspose2d(128,64,2,stride 2) (zero initialized), added to the backbone output.
  * Internal resampling matched to the data: 23-tap interpolation for up-sampling, sensor-MTF blur + decimation for down-sampling.
  * Factorized convolutions: each 3x3 64->64 conv of the original backbone -> 3x3 64->32 (no bias) + 1x1 32->64 (activation-aware
    SVD); each 3x3 128->128 conv of W2 -> 1x1 128->384, depthwise 3x3, 1x1 384->128 (CP rank 384).
"""
import importlib.util
from pathlib import Path

import torch
from torch import nn

from .resampling import Interp23, MTFDown, Up23
from .sensors import SENSORS

UPSTREAM = Path(__file__).resolve().parents[1] / 'third_party' / 'SSA-MRN' / 'network.py'
SSAI_K = 4
BACKBONE_RANK, W2_CP_RANK, W2_WIDTH, W2_DEPTH, STEM = 32, 384, 128, 8, 64


def _official_network():
    if not UPSTREAM.is_file():
        raise FileNotFoundError(f'SSA-MRN submodule missing: run `git submodule update --init` ({UPSTREAM})')
    spec = importlib.util.spec_from_file_location('ssamrn_official_network', UPSTREAM)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.PansharpeningNet


class SSAMRNCore(_official_network()):
    """Official SSA-MRN layers (K = 4) with an explicit low-resolution MS input.

    The official ``forward(pan, lms)`` refers to an undefined ``ms``; its three stages need PAN and LMS at full resolution and the
    original MS at 1/4 resolution. Module and parameter names are those of the official code.
    """

    def __init__(self, channels):
        super().__init__(channels)

    def _attend(self, pan, features, ms, blocks, fusion, activation):
        outputs = [blocks[b](pan, torch.cat([features, ms[:, b:b + 1]], dim=1)) for b in range(self.channels)]
        return activation(fusion(torch.cat(outputs, dim=1)))

    def forward(self, pan, lms, ms):
        n, channels, h, w = lms.shape
        if channels != self.channels or h % 4 or w % 4:
            raise ValueError(f'Invalid LMS shape: {tuple(lms.shape)}')
        if pan.shape != (n, 1, h, w) or ms.shape != (n, channels, h // 4, w // 4):
            raise ValueError('Expected PAN and LMS at full resolution and MS at 1/4 resolution')
        pan_updown = self.prelu(self.conv1t1(self.upsample1(self.downsample1(pan))))
        features = self.backbone(self.cov2t64(torch.cat([lms, pan, pan_updown], dim=1)))
        res = self.conv64t48(features) + lms
        res = res + self._attend(pan, res, lms, self.SSA_blocks, self.conv48tnum1, self.prelu1)

        res_half = self.downsample100(res)
        ms_half = self.upsample100(ms)
        res_half = res_half + self._attend(self.downsample100(pan), res_half, ms_half, self.SSA_blocks1, self.conv48tnum2, self.prelu2)

        res_quarter = self.downsample200(res_half)
        pan_ms = self._attend(self.downsample2(pan), res_quarter, ms, self.SSA_blocks2, self.conv48tnum3, self.prelu3)

        out = self.conv2ctc1(torch.cat([ms, pan_ms], dim=1))
        out = self.conv2ctc2(torch.cat([self.upsample101(out), res_half], dim=1))
        return self.conv2ctc3(torch.cat([self.upsample102(out), res], dim=1))


class Block(nn.Module):
    """Residual block of the W2 branch: x + conv3x3(relu(conv3x3(x)))."""

    def __init__(self, c):
        super().__init__(); self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x): return x + self.net(x)


class Parallel(nn.Module):
    """Original backbone plus the W2 branch at half resolution; the branch output is zero at initialization."""

    def __init__(self, original):
        super().__init__(); self.original = original
        self.branch = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(4 * STEM, W2_WIDTH, 1), *[Block(W2_WIDTH) for _ in range(W2_DEPTH)],
                                    nn.Conv2d(W2_WIDTH, 4 * STEM, 1), nn.PixelShuffle(2))
        nn.init.zeros_(self.branch[-2].weight); nn.init.zeros_(self.branch[-2].bias)

    def forward(self, x): return self.original(x) + self.branch(x)


class SMOC(nn.Module):
    """Wrapper whose ``core`` holds the network; inputs and output are normalized by the sensor's maximum DN."""

    def __init__(self, core, bands, sensor):
        super().__init__(); self.core, self.bands, self.sensor = core, bands, sensor

    def forward(self, pan, lms, ms): return self.core(pan, lms, ms)


# ----------------------------------------------------------------------------------------------------------------------------------
# Structure helpers

def factor_targets(model):
    """(name, parent, key, group) of the 3x3 convolutions of the original backbone ('bb') and of the W2 branch ('w2')."""
    out = []; par = model.core.backbone
    for i, blk in enumerate(par.original):
        out += [(f'bb{i}.conv20', blk, 'conv20', 'bb'), (f'bb{i}.conv21', blk, 'conv21', 'bb')]
    for i, blk in enumerate(par.branch):
        if hasattr(blk, 'net'): out += [(f'w2_{i}.0', blk.net, 0, 'w2'), (f'w2_{i}.2', blk.net, 2, 'w2')]
    return out


def get_child(parent, key): return getattr(parent, key) if isinstance(key, str) else parent[key]


def set_child(parent, key, module):
    if isinstance(key, str): setattr(parent, key, module)
    else: parent[key] = module


def bottleneck(c, r): return nn.Sequential(nn.Conv2d(c, r, 3, padding=1, bias=False), nn.Conv2d(r, c, 1))


def separable(c, r):
    return nn.Sequential(nn.Conv2d(c, r, 1, bias=False), nn.Conv2d(r, r, 3, padding=1, groups=r, bias=False), nn.Conv2d(r, c, 1))


@torch.no_grad()
def to_2x2(model):
    """W2 input PixelUnshuffle + 1x1 -> the equal Conv2d(64,128,2,stride 2); output 1x1 + PixelShuffle -> zero ConvTranspose2d(128,64,2,2)."""
    par = model.core.backbone; br = par.branch
    if not (isinstance(br[0], nn.PixelUnshuffle) and isinstance(br[-1], nn.PixelShuffle)): raise ValueError('unexpected W2 branch')
    w_in = br[1]; cin = w_in.in_channels // 4
    with torch.random.fork_rng(devices=[]):
        new_in = nn.Conv2d(cin, w_in.out_channels, 2, stride=2)
        out = nn.ConvTranspose2d(br[-2].in_channels, br[-2].out_channels // 4, 2, stride=2)
    for p in out.parameters(): nn.init.zeros_(p)
    new_in.weight.copy_(w_in.weight.reshape(w_in.out_channels, cin, 2, 2)); new_in.bias.copy_(w_in.bias)
    par.branch = nn.Sequential(new_in, *list(br)[2:-2], out)
    return model


def match_resampling(model, sensor):
    """Replace the official bilinear resampling by fixed operators that follow the data grid (no parameters added)."""
    c = model.core
    c.upsample1 = Interp23(4); c.upsample100 = Up23(1)
    c.downsample1 = MTFDown(sensor, 4, 2)
    c.downsample100 = MTFDown(sensor, 2, 0); c.downsample200 = MTFDown(sensor, 2, 1); c.downsample2 = MTFDown(sensor, 4, 2)
    c.upsample101 = Up23(1); c.upsample102 = Up23(0)
    return model


def _base(sensor, seed):
    bands = SENSORS[sensor]['bands']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed); core = SSAMRNCore(bands); core.backbone = Parallel(core.backbone)
    return SMOC(core, bands, sensor)


def _factorized_structure(model, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _n, parent, key, g in factor_targets(model):
            c = get_child(parent, key).out_channels
            set_child(parent, key, bottleneck(c, BACKBONE_RANK) if g == 'bb' else separable(c, W2_CP_RANK))
    return model


def build_trunk(sensor, seed=42):
    """Full-size SMOC before factorization (trained for the first 120 epochs). ``sensor`` is the training sensor."""
    return match_resampling(to_2x2(_base(sensor, seed)), sensor)


def build_smoc(sensor, seed=42):
    """Factorized SMOC, the structure of the released weights. ``sensor`` is the training sensor (its MTF is used inside)."""
    return match_resampling(to_2x2(_factorized_structure(_base(sensor, seed), seed)), sensor)


def load_smoc(path, map_location='cpu'):
    """Load a released checkpoint (dict with 'model', 'sensor', 'seed')."""
    ck = torch.load(path, map_location=map_location, weights_only=True)
    model = build_smoc(ck['sensor'], ck['seed']); model.load_state_dict(ck['model'], strict=True)
    return model.eval(), ck


# ----------------------------------------------------------------------------------------------------------------------------------
# Size measures

def used_parameters(model):
    """Parameters reached by forward(); the official code also defines layers that its forward never uses."""
    seen, total = set(), [0]
    def hook(m, _i, _o):
        for p in m.parameters(recurse=False):
            if id(p) not in seen: seen.add(id(p)); total[0] += p.numel()
    hs = [m.register_forward_hook(hook) for m in model.modules()]
    try:
        b = model.bands
        with torch.inference_mode(): model.eval()(torch.zeros(1, 1, 64, 64), torch.zeros(1, b, 64, 64), torch.zeros(1, b, 16, 16))
    finally:
        for h in hs: h.remove()
    return total[0]


def conv_macs(model, size=256):
    """Multiply-accumulates of every Conv2d / ConvTranspose2d for one size x size input (fixed resampling filters excluded)."""
    total = [0]
    def conv(m, _i, o): total[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def convt(m, i, _o): total[0] += i[0].numel() * m.out_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups
    hs = [m.register_forward_hook(conv) for m in model.modules() if type(m) is nn.Conv2d]
    hs += [m.register_forward_hook(convt) for m in model.modules() if type(m) is nn.ConvTranspose2d]
    try:
        b = model.bands
        with torch.inference_mode(): model.eval()(torch.zeros(1, 1, size, size), torch.zeros(1, b, size, size), torch.zeros(1, b, size // 4, size // 4))
    finally:
        for h in hs: h.remove()
    return total[0]
