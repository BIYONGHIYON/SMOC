"""Post-training factorization used between the two training phases of SMOC (epoch 120 -> factorized model -> 30 more epochs).

* Original backbone 3x3 64->64 convolutions: activation-aware truncated SVD to rank 32 (minimizes E||Wx - ABx||^2 over the unfolded
  3x3 inputs of 512 training patches drawn with ``numpy.random.default_rng(0)``).
* W2 branch 3x3 128->128 convolutions: CP decomposition of rank 384 by alternating least squares (150 iterations, seed 0) ->
  1x1, depthwise 3x3, 1x1.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .network import bottleneck, factor_targets, get_child, separable, set_child, BACKBONE_RANK, W2_CP_RANK

CAL_PATCHES, CAL_SEED, CP_ITERS = 512, 0, 150


def calibration_indices(n):
    return np.sort(np.random.default_rng(CAL_SEED).choice(n, CAL_PATCHES, replace=False))


@torch.no_grad()
def second_moments(model, batches, device):
    """Uncentered second moment of the unfolded 3x3 inputs of every backbone convolution (float64, CPU)."""
    model = model.to(device).eval(); acc, cnt, hooks = {}, {}, []
    def make(name):
        def hook(_m, inp, _o):
            x = F.unfold(inp[0].float(), 3, padding=1).transpose(1, 2).reshape(-1, inp[0].shape[1] * 9)
            g = (x.T @ x).cpu().double(); acc[name] = acc[name] + g if name in acc else g; cnt[name] = cnt.get(name, 0) + x.shape[0]
        return hook
    for n, parent, key, g in factor_targets(model):
        if g == 'bb': hooks.append(get_child(parent, key).register_forward_hook(make(n)))
    for b in batches: model(*[t.to(device) for t in b])
    for h in hooks: h.remove()
    return {n: acc[n] / cnt[n] for n in acc}


def svd_factor(conv, sigma, r):
    W = conv.weight.detach().double().cpu().reshape(conv.out_channels, -1)
    lam, Q = torch.linalg.eigh(sigma); lam = lam.clamp_min(lam.max() * 1e-9)
    U, S, Vh = torch.linalg.svd(W @ (Q * lam.sqrt()), full_matrices=False)
    A = U[:, :r] * S[:r]; B = Vh[:r] @ (Q / lam.sqrt()).T
    new = bottleneck(conv.in_channels, r)
    new[0].weight.copy_(B.reshape(r, conv.in_channels, 3, 3).float()); new[1].weight.copy_(A.reshape(-1, r, 1, 1).float())
    new[1].bias.copy_(conv.bias.detach().cpu())
    return new, float(1 - (S[:r] ** 2).sum() / (S ** 2).sum())


def cp_factor(conv, R, iters=CP_ITERS, seed=CAL_SEED):
    T = conv.weight.detach().double().cpu().reshape(conv.out_channels, conv.in_channels, 9); I, J, K = T.shape
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(I, R, generator=g, dtype=torch.float64) / R ** .5; B = torch.randn(J, R, generator=g, dtype=torch.float64) / R ** .5
    C = torch.randn(K, R, generator=g, dtype=torch.float64)
    T1 = T.reshape(I, J * K); T2 = T.permute(1, 0, 2).reshape(J, I * K); T3 = T.permute(2, 0, 1).reshape(K, I * J); eye = torch.eye(R, dtype=torch.float64)
    kr = lambda X, Y: (X[:, None, :] * Y[None, :, :]).reshape(-1, R)
    for _ in range(iters):
        G = (B.T @ B) * (C.T @ C); A = torch.linalg.solve(G + 1e-9 * G.diagonal().mean() * eye, (T1 @ kr(B, C)).T).T
        G = (A.T @ A) * (C.T @ C); B = torch.linalg.solve(G + 1e-9 * G.diagonal().mean() * eye, (T2 @ kr(A, C)).T).T
        G = (A.T @ A) * (B.T @ B); C = torch.linalg.solve(G + 1e-9 * G.diagonal().mean() * eye, (T3 @ kr(A, B)).T).T
    na, nb, nc = A.norm(dim=0), B.norm(dim=0), C.norm(dim=0); s = (na * nb * nc).clamp_min(1e-30) ** (1 / 3)
    A, B, C = A / na.clamp_min(1e-30) * s, B / nb.clamp_min(1e-30) * s, C / nc.clamp_min(1e-30) * s
    err = float(((torch.einsum('ir,jr,kr->ijk', A, B, C) - T) ** 2).sum() / (T ** 2).sum())
    new = separable(J, R)
    new[0].weight.copy_(B.T.reshape(R, J, 1, 1).float()); new[1].weight.copy_(C.T.reshape(R, 1, 3, 3).float())
    new[2].weight.copy_(A.reshape(I, R, 1, 1).float()); new[2].bias.copy_(conv.bias.detach().cpu())
    return new, err


@torch.no_grad()
def factorize(trunk, sigma):
    """Trained full-size model -> factorized model with the parameter names of ``build_smoc``; returns (model, report)."""
    m = copy.deepcopy(trunk).cpu(); report = {'bb_energy_lost': [], 'w2_relative_error': []}
    for n, parent, key, g in factor_targets(m):
        conv = get_child(parent, key)
        if g == 'bb': new, e = svd_factor(conv, sigma[n], BACKBONE_RANK); report['bb_energy_lost'].append(e)
        else: new, e = cp_factor(conv, W2_CP_RANK); report['w2_relative_error'].append(e)
        set_child(parent, key, new)
    return m, {k: float(np.mean(v)) for k, v in report.items()}
