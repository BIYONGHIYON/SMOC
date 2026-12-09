"""Train SMOC on one PanCollection sensor (QB, GF2 or WV3) with the recipe of the paper.

  1. Cache: training/validation patches divided by the sensor's maximum DN (float32 .npy) and their 2x coarser pairs.
  2. Trunk: full-size SMOC (build_trunk), Adam (0.9, 0.999), batch 32, FP16 autocast + GradScaler, lr 1e-4 constant, 120 epochs.
     Loss = L1(Y, GT) + lambda * mean(1 - cos(Y_p, GT_p)) + c * L1(Y', GT'), lambda = 1.2, c = 0.25 (Y' on the coarse pair).
  3. Factorization of the epoch-120 weights (smoc/factorize.py; 512 calibration patches).
  4. Decay: the factorized model, new Adam, 30 epochs of cosine decay 1e-4 -> 1e-6, same loss.
     The released weights are the decay-phase weights with the lowest validation MSE (epoch 0 = the factorized start included).

  python scripts/train.py --data-root /path/to/PanCollection --sensor QB --seed 42 --work runs/QB_s42

This is a clean re-implementation of the training code used for the released weights (CtrS repository, experiment 90). The model
construction, coarse pairs and factorization are verified to be identical; bitwise-identical training on GPU is not guaranteed.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoc.factorize import CAL_PATCHES, calibration_indices, factorize, second_moments  # noqa: E402
from smoc.network import build_smoc, build_trunk  # noqa: E402
from smoc.sensors import SENSORS, CoarsePairs, data_files  # noqa: E402

KEYS = ('pan', 'lms', 'ms', 'gt')


def setup(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def build_cache(data_root, sensor, cache, device):
    """Normalized float32 copies of train/val and their 2x coarser pairs (built once)."""
    cache.mkdir(parents=True, exist_ok=True); maxv = np.float32(SENSORS[sensor]['max_value']); nb = SENSORS[sensor]['bands']
    for split in ('train', 'val'):
        if (cache / f'coarse_{split}_gt.npy').exists(): continue
        with h5py.File(Path(data_root) / data_files(sensor)[split], 'r') as f:
            for k in KEYS:
                ds = f[k]; arr = np.lib.format.open_memmap(cache / f'{split}_{k}.npy', mode='w+', dtype=np.float32, shape=ds.shape)
                for i in range(0, len(ds), 128): arr[i:i + 128] = np.asarray(ds[i:i + 128], dtype=np.float32) / maxv
                arr.flush(); del arr
        src = {k: np.load(cache / f'{split}_{k}.npy', mmap_mode='r') for k in KEYS}; n, _, h, w = src['gt'].shape
        shapes = {'pan': (n, 1, h // 2, w // 2), 'lms': (n, nb, h // 2, w // 2), 'ms': (n, nb, h // 8, w // 8), 'gt': (n, nb, h // 2, w // 2)}
        out = {k: np.lib.format.open_memmap(cache / f'coarse_{split}_{k}.npy', mode='w+', dtype=np.float32, shape=shapes[k]) for k in KEYS}
        cp = CoarsePairs(sensor, device)
        for i in range(0, n, 256):
            for k, v in zip(KEYS, cp(torch.from_numpy(np.array(src['pan'][i:i + 256])).to(device), torch.from_numpy(np.array(src['gt'][i:i + 256])).to(device))):
                out[k][i:i + len(v)] = v.cpu().numpy()
        for k in KEYS: out[k].flush()
        print(f'cache {sensor} {split}: {n} patches', flush=True)


def load_cache(cache, split, coarse=False):
    return {k: np.load(cache / f"{'coarse_' if coarse else ''}{split}_{k}.npy", mmap_mode='r') for k in KEYS}


def batch(c, idx, device): return [torch.from_numpy(np.array(c[k][idx], copy=True)).to(device) for k in KEYS]


def spectral_loss(p, g):
    norm = p.norm(dim=1) * g.norm(dim=1); mask = norm > 1e-12; cos = (p * g).sum(1) / norm.clamp_min(1e-12)
    return (1 - cos)[mask].mean()


@torch.inference_mode()
def validation_mse(m, c, device, micro=32):
    m.eval(); total, elements = 0., 0
    for i in range(0, len(c['pan']), micro):
        b = batch(c, slice(i, i + micro), device); p = m(*b[:3]).float()
        if not torch.isfinite(p).all(): raise FloatingPointError('non-finite validation')
        total += float((p - b[3]).square().double().sum()); elements += b[3].numel()
    return total / elements


def run_phase(m, cfg, cache, device, epochs, lr_at, seed, log, select=False):
    """Train m for `epochs`; returns (last state, best state by validation MSE incl. epoch 0, best epoch, history)."""
    tr, trc, va = load_cache(cache, 'train'), load_cache(cache, 'train', True), load_cache(cache, 'val')
    n = len(tr['pan']); steps = math.ceil(n / cfg.batch); amp = device.type == 'cuda'
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr_start); scaler = torch.amp.GradScaler(device.type, init_scale=1024., enabled=amp)
    gen = torch.Generator().manual_seed(seed + 100000); history = []
    best_val, best_state, best_epoch = None, None, 0
    if select:
        best_val = validation_mse(m, va, device); best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        history.append(dict(epoch=0, val_mse=best_val)); log(dict(epoch=0, val_mse=best_val))
    for epoch in range(epochs):
        t0 = time.monotonic(); m.train(); lr = lr_at(epoch)
        for g in opt.param_groups: g['lr'] = lr
        order = torch.randperm(n, generator=gen); acc = 0.
        for bi in range(steps):
            idx = order[bi * cfg.batch:(bi + 1) * cfg.batch].numpy(); b = batch(tr, idx, device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp): p = m(*b[:3])
            loss = (p.float() - b[3]).abs().mean() + cfg.spectral_weight * spectral_loss(p.float(), b[3])
            bc = batch(trc, idx, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp): pc = m(*bc[:3])
            loss = loss + cfg.coarse_weight * (pc.float() - bc[3]).abs().mean()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); acc += float(loss.detach())
        rec = dict(epoch=epoch + 1, lr=lr, train_loss=acc / steps, seconds=time.monotonic() - t0)
        if select:
            rec['val_mse'] = validation_mse(m, va, device)
            if rec['val_mse'] < best_val:
                best_val, best_epoch = rec['val_mse'], epoch + 1; best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        history.append(rec); log(rec)
    last = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    return last, best_state, best_epoch, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', required=True); ap.add_argument('--sensor', required=True, choices=['QB', 'GF2', 'WV3'])
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--work', required=True, help='output folder (cache, logs, weights)')
    ap.add_argument('--trunk-epochs', type=int, default=120); ap.add_argument('--decay-epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--lr-start', type=float, default=1e-4); ap.add_argument('--lr-end', type=float, default=1e-6)
    ap.add_argument('--spectral-weight', type=float, default=1.2); ap.add_argument('--coarse-weight', type=float, default=0.25)
    ap.add_argument('--cache', help='cache folder (default: <work>/cache)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    cfg = ap.parse_args(); device = torch.device(cfg.device); work = Path(cfg.work); work.mkdir(parents=True, exist_ok=True)
    cache = Path(cfg.cache) if cfg.cache else work / 'cache'; logf = (work / 'log.jsonl').open('a', encoding='utf8')
    def log(rec): rec = dict(rec); print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + '\n'); logf.flush()
    setup(cfg.seed); build_cache(cfg.data_root, cfg.sensor, cache, device)

    # 1) trunk
    setup(cfg.seed); trunk = build_trunk(cfg.sensor, cfg.seed).to(device)
    log(dict(phase='trunk', epochs=cfg.trunk_epochs))
    last, _, _, _ = run_phase(trunk, cfg, cache, device, cfg.trunk_epochs, lambda e: cfg.lr_start, cfg.seed, log)
    torch.save(dict(model=last, sensor=cfg.sensor, seed=cfg.seed, epoch=cfg.trunk_epochs), work / 'trunk_last.pt')

    # 2) factorization
    tr = load_cache(cache, 'train'); idx = calibration_indices(len(tr['pan']))
    cal = {k: torch.from_numpy(np.array(tr[k][idx])) for k in ('pan', 'lms', 'ms')}
    batches = [tuple(cal[k][i:i + 32] for k in ('pan', 'lms', 'ms')) for i in range(0, CAL_PATCHES, 32)]
    trunk = build_trunk(cfg.sensor, cfg.seed); trunk.load_state_dict(last)
    fact, report = factorize(trunk, second_moments(trunk, batches, device)); log(dict(phase='factorize', **report))

    # 3) decay
    setup(cfg.seed); m = build_smoc(cfg.sensor, cfg.seed); m.load_state_dict(fact.state_dict(), strict=True); m = m.to(device)
    def cosine(e):
        d = cfg.decay_epochs
        return cfg.lr_end if d < 2 else cfg.lr_end + .5 * (cfg.lr_start - cfg.lr_end) * (1 + math.cos(math.pi * e / (d - 1)))
    log(dict(phase='decay', epochs=cfg.decay_epochs))
    _, best, best_epoch, _ = run_phase(m, cfg, cache, device, cfg.decay_epochs, cosine, cfg.seed, log, select=True)
    out = work / f'smoc_{cfg.sensor}_s{cfg.seed}.pt'
    torch.save(dict(model=best, sensor=cfg.sensor, seed=cfg.seed, best_epoch=best_epoch), out); log(dict(saved=str(out), best_epoch=best_epoch))


if __name__ == '__main__':
    main()
