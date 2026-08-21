"""
Shared geometry primitives for the diversity samplers.

`_coreset_order` was previously in score.py and `_kcenter_order` in pdada.py;
both are reproduced here verbatim so CoreSet and k-center selections are
bit-identical to the runs recorded in ADACAN-v2/v3.
"""
import numpy as np
import torch


def _minmax(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def _coreset_order(pool_feats, labeled_feats, budget):
    """Greedy k-center (Sener & Savarese CoreSet): each pick maximizes the min
    distance to labeled-set u already-chosen. Differs from _kcenter_order in that
    the initial distances are measured against the LABELED features, so picks
    complement the existing labels instead of re-covering them."""
    n = pool_feats.shape[0]
    budget = min(budget, n)
    mind = torch.cdist(pool_feats, labeled_feats).min(dim=1).values
    chosen = []
    while len(chosen) < budget:
        j = int(torch.argmax(mind).item())
        chosen.append(j)
        dj = torch.cdist(pool_feats, pool_feats[j:j + 1]).squeeze(1)
        mind = torch.minimum(mind, dj)
        mind[j] = -1.0
    return chosen


def _kcenter_order(feats, seed_local, budget):
    """Greedy k-center (farthest-point) over rows of `feats` (n_cand, D). Start at
    row `seed_local`, then repeatedly add the row whose min-distance to the chosen
    set is largest. Returns up to `budget` row indices -> a diverse spread."""
    n = feats.shape[0]
    budget = min(budget, n)
    chosen = [int(seed_local)]
    if budget <= 1:
        return chosen[:budget]
    mind = torch.cdist(feats, feats[chosen[0]:chosen[0] + 1]).squeeze(1)
    mind[chosen[0]] = -1.0
    while len(chosen) < budget:
        j = int(torch.argmax(mind).item())
        chosen.append(j)
        dj = torch.cdist(feats, feats[j:j + 1]).squeeze(1)
        mind = torch.minimum(mind, dj)
        mind[j] = -1.0
    return chosen
