"""
Label-distribution matching (LDM) — LAMDA's training-time source re-weighting.

Sampler-agnostic: estimate the target label distribution from the labeled target
set (true labels) plus confident target pseudo-labels, then build a
WeightedRandomSampler so SOURCE minibatches follow that distribution (combating
source↔target label shift). Activated via --ldm; only the source loader's sampler
changes, the rest of CAN training is untouched.

Estimation mirrors the LAMDA repo's update_proto:
    sampled_dist = L1_normalize( samp_hist + plbl_hist + 1 )
where samp_hist is the true-label histogram of the labeled target set and
plbl_hist is the confidence-weighted predicted-label histogram of confident pool
samples (top1 − top2 gap > Δ).
"""
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def estimate_target_label_dist(ctx, init_labels, cumulative_idx,
                               target_unl_labels, delta=0.8, max_pseudo=None):
    """Return an (num_classes,) L1-normalised estimate of the target label dist.

    max_pseudo bounds how many confident pseudo-labels contribute (the repo's
    nplbl_ceil = 2*round*budget): we keep the top-`max_pseudo` by confidence so the
    pseudo-label histogram stays comparable in scale to the true-label histogram,
    instead of being swamped by thousands of (possibly biased) confident guesses.
    None = no cap (use all confident pool samples)."""
    C = ctx.num_classes

    # true labels of the labeled target set: initial labeled ∪ cumulative selected
    labeled = []
    if init_labels is not None and len(init_labels) > 0:
        labeled.append(np.asarray(init_labels).astype(int))
    if len(cumulative_idx) > 0:
        labeled.append(np.asarray(target_unl_labels)[np.asarray(cumulative_idx, dtype=int)].astype(int))
    if labeled:
        samp_labels = np.concatenate(labeled)
        samp_hist = np.bincount(samp_labels, minlength=C).astype(np.float64)
    else:
        samp_hist = np.zeros(C, dtype=np.float64)

    # confidence-weighted histogram of the pseudo-label set.
    probs = ctx.pool_probs(T=1.0).numpy()                 # (N_avail, C)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    pidx = getattr(ctx, 'ldm_pseudo_indices', None)
    if pidx is not None:
        # LAMDA wo_plbl herding-derived pseudo set (already bounded by nplbl_ceil,
        # and herding-diverse) — use it exactly.
        pidx = np.asarray(pidx, dtype=int)
    else:
        # generic fallback (e.g. clue --ldm on): confident samples (gap > Δ),
        # capped to the top-`max_pseudo` by confidence so the pseudo histogram
        # stays comparable in scale to the true-label histogram.
        top2 = np.sort(probs, axis=1)[:, -2:]
        gap = top2[:, 1] - top2[:, 0]                     # top1 − top2
        pidx = np.where(gap > delta)[0]
        if max_pseudo is not None and len(pidx) > max_pseudo:
            pidx = pidx[np.argsort(-conf[pidx])[:max_pseudo]]
    plbl_hist = np.bincount(pred[pidx], weights=conf[pidx],
                            minlength=C).astype(np.float64)

    dist = samp_hist + plbl_hist + 1.0                    # +1 smoothing
    return dist / dist.sum()


def build_source_sampler(source_labels, sampled_dist, num_classes):
    """WeightedRandomSampler over the source dataset so drawn minibatches follow
    `sampled_dist` by class. Weight per sample = sampled_dist[y] / count(y)."""
    source_labels = np.asarray(source_labels).astype(int)
    counts = np.bincount(source_labels, minlength=num_classes)
    weights = np.zeros(len(source_labels), dtype=np.float64)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[source_labels == c] = sampled_dist[c] / counts[c]
    return WeightedRandomSampler(weights.tolist(), num_samples=len(source_labels),
                                 replacement=True)
