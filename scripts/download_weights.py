"""Download the released SMOC weights (3 sensors x 3 seeds) from the GitHub release and check their SHA-256.

  python scripts/download_weights.py            # all nine files into weights/
  python scripts/download_weights.py --sensor WV3
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = 'https://github.com/BIYONGHIYON/SMOC/releases/download/weights-v1'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sensor', choices=['QB', 'GF2', 'WV3']); ap.add_argument('--out', default=str(ROOT / 'weights'))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    expected = dict(line.split()[::-1] for line in (ROOT / 'weights' / 'SHA256SUMS').read_text().splitlines() if line.strip())
    for name, digest in sorted(expected.items()):
        if a.sensor and f'_{a.sensor}_' not in name: continue
        dest = out / name
        if not (dest.exists() and sha256(dest) == digest):
            print('downloading', name, flush=True); urllib.request.urlretrieve(f'{RELEASE}/{name}', dest)
        if sha256(dest) != digest: sys.exit(f'SHA-256 mismatch: {name}')
        print('ok', name)


if __name__ == '__main__':
    main()
