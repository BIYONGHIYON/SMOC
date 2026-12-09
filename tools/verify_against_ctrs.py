"""Check that this package reproduces the original SMOC code of the CtrS project bit for bit.

  git clone https://github.com/BIYONGHIYON/CtrS.git && cd CtrS && git checkout 12c0055 && git submodule update --init SSA-MRN/references/upstream
  python scripts/download_weights.py                               # in SMOC: weights/smoc_<sensor>_s<seed>.pt
  python tools/verify_against_ctrs.py /path/to/CtrS /path/to/SMOC

For each released SMOC weight file, the original model code of CtrS experiment 90 and this package load the same weights (strict) and
are run on random inputs; raw outputs and corrected outputs (calibration for WV3->WV2, projection) must differ by exactly 0.
If needed, copy SSA-MRN/references/upstream/network.py to
SSA-MRN/experiments/performance/43_normalized_parallel_capacity/provenance/source/references/upstream/network.py
in the CtrS checkout before running the comparison.
"""
import sys, json, importlib.util
from pathlib import Path
import torch
torch.set_num_threads(4)
ROOT = Path(sys.argv[1]); NEW = Path(sys.argv[2])
PERF = ROOT/'SSA-MRN/experiments/performance'
weights = NEW / 'weights'
checkpoints = sorted(weights / f'smoc_{sensor}_s{seed}.pt'
                     for sensor in ('GF2', 'QB', 'WV3') for seed in (42, 43, 44))
missing = [p.name for p in checkpoints if not p.is_file()]
if missing:
    raise SystemExit('Download the SMOC checkpoints first. Missing ' + ', '.join(missing))
sys.path.insert(0, str(ROOT/'SSA-MRN'))
def load(name, p):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
M90 = load('m90', PERF/'90_dataset_matched_internal_resampling/model.py'); M90.OUT_IMPL['value'] = 'convT'
P90 = load('p90', PERF/'90_dataset_matched_internal_resampling/prepare.py')
C82 = load('c82', PERF/'82_cross_sensor_band_calibration/prepare.py')
sys.path.insert(0, str(NEW))
from smoc.network import build_smoc, used_parameters, conv_macs
from smoc.corrections import correct
from smoc.sensors import SENSORS
res = {}
for ck_path in checkpoints:
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    sensor = ck['sensor']; seed = ck['seed']; b = SENSORS[sensor]['bands']
    old = M90.Model('CK', b, seed, sensor=sensor); old.load_state_dict(ck['model'], strict=True); old.eval()
    new = build_smoc(sensor, seed); new.load_state_dict(ck['model'], strict=True); new.eval()
    assert list(old.state_dict().keys()) == list(new.state_dict().keys())
    g = torch.Generator().manual_seed(0)
    targets = [sensor] + (['WV2'] if sensor == 'WV3' else [])
    out = dict(best_epoch=ck.get('best_epoch'), used_params=used_parameters(new), gmac=conv_macs(new)/1e9)
    for tgt in targets:
        pan = torch.rand(2,1,128,128,generator=g)*0.4+0.05; lms = torch.rand(2,b,128,128,generator=g)*0.4+0.05; ms = torch.rand(2,b,32,32,generator=g)*0.4+0.05
        with torch.no_grad():
            raw_o = old(pan,lms,ms); raw_n = new(pan,lms,ms)
            o = old
            if tgt != sensor:
                ref = json.loads((PERF/'82_cross_sensor_band_calibration/results/reference_stats'/f'{sensor}.json').read_text())
                o = C82.Calibrated(old, ref, 'scene')
            o = P90.FastProjected(o, tgt)
            fo = o(pan,lms,ms); fn = correct(new, sensor, tgt)(pan,lms,ms)
        out[tgt] = dict(raw_max_abs=float((raw_o-raw_n).abs().max()), corrected_max_abs=float((fo-fn).abs().max()), out_range=float(fn.abs().max()))
        if out[tgt]['raw_max_abs'] != 0 or out[tgt]['corrected_max_abs'] != 0:
            raise RuntimeError(f'{ck_path.name} on {tgt} differs from CtrS: {out[tgt]}')
    res[Path(ck_path).stem] = out; print(Path(ck_path).stem, json.dumps(out), flush=True)
json.dump(res, open('verify_result.json','w'), indent=1)
