"""Evaluate SMOC on the PanCollection test sets (reduced resolution, optional full resolution).

Examples
  # trained sensors (projection only), three seeds
  python scripts/evaluate.py --data-root /path/to/PanCollection --sensor QB --target QB
  # unseen WV2 with WV3 weights (band-ratio calibration + projection)
  python scripts/evaluate.py --data-root /path/to/PanCollection --sensor WV3 --target WV2
  # ablations
  python scripts/evaluate.py ... --no-calibration --no-projection

Inputs are divided by the target sensor's maximum DN (QB/WV3/WV2 2047, GF2 1023) and outputs multiplied back.
RR metrics follow DLPan-Toolbox; PSNR is the per-band PSNR with peak 2047 averaged over bands (the convention of the paper).
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoc.corrections import correct  # noqa: E402
from smoc.metrics import fr_metrics, rr_metrics  # noqa: E402
from smoc.network import load_smoc  # noqa: E402
from smoc.sensors import SENSORS, data_files  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[1] / 'weights'


def predict(net, pan, lms, ms, scale, device):
    x = [torch.from_numpy((np.asarray(a, dtype=np.float64) / scale).astype('float32')).unsqueeze(0).to(device) for a in (pan, lms, ms)]
    with torch.no_grad(): y = net(*x)
    out = y[0].double().cpu().numpy() * scale
    if not np.isfinite(out).all(): raise FloatingPointError('non-finite prediction')
    return out


def evaluate(net, data_root, target, device, full_resolution=False):
    scale = SENSORS[target]['max_value']; rows = []
    with h5py.File(Path(data_root) / data_files(target)['RR'], 'r') as f:
        for i in range(len(f['pan'])):
            a = {k: np.asarray(f[k][i], dtype=np.float64) for k in ('pan', 'lms', 'ms', 'gt')}
            rows.append(dict(index=i, RR=rr_metrics(a['gt'], predict(net, a['pan'], a['lms'], a['ms'], scale, device))))
    if full_resolution:
        with h5py.File(Path(data_root) / data_files(target)['FR'], 'r') as f:
            for i in range(len(f['pan'])):
                b = {k: np.asarray(f[k][i], dtype=np.float64) for k in ('pan', 'lms', 'ms')}
                rows[i]['FR'] = fr_metrics(predict(net, b['pan'], b['lms'], b['ms'], scale, device), b['lms'], b['ms'], b['pan'])
    mean = {p: {k: float(np.mean([r[p][k] for r in rows])) for k in rows[0][p]} for p in ('RR', 'FR') if p in rows[0]}
    return rows, mean


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', required=True, help='folder that contains the PanCollection sensor folders')
    ap.add_argument('--sensor', required=True, choices=['QB', 'GF2', 'WV3'], help='training sensor of the weights')
    ap.add_argument('--target', help='test sensor (default: --sensor; WV2 for the cross-sensor test with WV3 weights)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--weights-dir', default=str(WEIGHTS))
    ap.add_argument('--no-calibration', action='store_true'); ap.add_argument('--no-projection', action='store_true')
    ap.add_argument('--full-resolution', action='store_true', help='also compute QNR on the full-resolution test set')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', help='write per-scene and mean metrics to this JSON file')
    a = ap.parse_args(); target = a.target or a.sensor
    if SENSORS[target]['bands'] != SENSORS[a.sensor]['bands']: raise SystemExit('training and target sensors must have the same band count')
    per_seed = {}
    for seed in a.seeds:
        model, _ = load_smoc(Path(a.weights_dir) / f'smoc_{a.sensor}_s{seed}.pt')
        net = correct(model.to(a.device), a.sensor, target, calibrate=not a.no_calibration, project=not a.no_projection)
        rows, mean = evaluate(net, a.data_root, target, a.device, a.full_resolution)
        per_seed[seed] = dict(mean=mean, rows=rows)
        print(f'seed {seed}: ' + '  '.join(f'{k} {v:.4f}' for k, v in mean['RR'].items()), flush=True)
    avg = {k: float(np.mean([per_seed[s]['mean']['RR'][k] for s in a.seeds])) for k in per_seed[a.seeds[0]]['mean']['RR']}
    print(f'mean of {len(a.seeds)} seeds ({a.sensor} -> {target}): ' + '  '.join(f'{k} {v:.4f}' for k, v in avg.items()))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(sensor=a.sensor, target=target, calibration=not a.no_calibration and target != a.sensor,
                                               projection=not a.no_projection, seeds=per_seed, mean_RR=avg), indent=1))


if __name__ == '__main__':
    main()
