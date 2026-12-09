"""Compute the band-ratio calibration statistics r_train of a training sensor from its PanCollection training H5.

  python scripts/compute_reference_stats.py --data-root /path/to/PanCollection --sensor WV3 --out reference_stats/WV3.json

r_train[b] = sum over all training patches of LMS_b / sum of PAN (ratio of channel means). Only the inputs are used, never GT.
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smoc.sensors import data_files  # noqa: E402


def training_stats(path, chunk=1024):
    with h5py.File(path, 'r') as f:
        n = len(f['pan']); sp = 0.; sb = None
        for s in range(0, n, chunk):
            pan = np.asarray(f['pan'][s:s + chunk], dtype=np.float64); lms = np.asarray(f['lms'][s:s + chunk], dtype=np.float64)
            sp += pan.sum(); b = lms.sum((0, 2, 3)); sb = b if sb is None else sb + b
    px = n * pan.shape[-1] * pan.shape[-2]
    return dict(patches=n, pan_mean_dn=sp / px, band_mean_dn=(sb / px).tolist(), ratio_of_means=(sb / sp).tolist())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-root', required=True); ap.add_argument('--sensor', required=True, choices=['QB', 'GF2', 'WV3'])
    ap.add_argument('--out', required=True); a = ap.parse_args()
    src = data_files(a.sensor)['train']; res = dict(sensor=a.sensor, source=src, **training_stats(Path(a.data_root) / src))
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res))


if __name__ == '__main__':
    main()
