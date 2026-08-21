"""
BADGE sampler — Batch Active learning by Diverse Gradient Embeddings
(Ash et al., ICLR 2020).

Faithful port of Ash's reference implementation (the version with the Zhang et al.
outer-product speedup): the gradient embedding g_i = (softmax − onehot(pred)) ⊗ f_i
is never materialized — k-means++ distances are computed via the outer-product
identity ‖g_i−g_c‖² = ‖p_i‖²‖e_i‖² + ‖p_c‖²‖e_c‖² − 2(p_i·p_c)(e_i·e_c). The first
center is the max-‖g‖ point; subsequent centers are sampled proportional to squared
distance (scipy.stats.rv_discrete). Pure selection function — CAN training untouched.

Only deviation from the reference: rv_discrete sampling is seeded with
RandomState(ctx.seed) (Ash uses the global RNG) so the selection is reproducible.
"""
import numpy as np
import torch
from scipy import stats

from ada_can.samplers.base import BaseSampler


def distance(X1, X2, mu):
    Y1, Y2 = mu
    X1_vec, X1_norm_square = X1
    X2_vec, X2_norm_square = X2
    Y1_vec, Y1_norm_square = Y1
    Y2_vec, Y2_norm_square = Y2
    dist = X1_norm_square * X2_norm_square + Y1_norm_square * Y2_norm_square - 2 * (X1_vec @ Y1_vec) * (X2_vec @ Y2_vec)
    # Numerical errors may cause the distance squared to be negative.
    assert np.min(dist) / np.max(dist) > -1e-4
    dist = np.sqrt(np.clip(dist, a_min=0, a_max=None))
    return dist


def init_centers(X1, X2, chosen, chosen_list, mu, D2, rng):
    if len(chosen) == 0:
        ind = np.argmax(X1[1] * X2[1])
        mu = [((X1[0][ind], X1[1][ind]), (X2[0][ind], X2[1][ind]))]
        D2 = distance(X1, X2, mu[0]).ravel().astype(float)
        D2[ind] = 0
    else:
        newD = distance(X1, X2, mu[-1]).ravel().astype(float)
        D2 = np.minimum(D2, newD)
        D2[chosen_list] = 0
        Ddist = (D2 ** 2) / sum(D2 ** 2)
        customDist = stats.rv_discrete(name='custm', values=(np.arange(len(Ddist)), Ddist))
        ind = customDist.rvs(size=1, random_state=rng)[0]
        while ind in chosen:
            ind = customDist.rvs(size=1, random_state=rng)[0]
        mu.append(((X1[0][ind], X1[1][ind]), (X2[0][ind], X2[1][ind])))
    chosen.add(ind)
    chosen_list.append(ind)
    return chosen, chosen_list, mu, D2


class BadgeSampler(BaseSampler):
    name = 'badge'
    display_name = 'BADGE'

    def select(self, ctx, budget):
        logits, feats = ctx.pool_logits_features()
        probs = torch.softmax(logits, dim=1).numpy()        # (N, C), no 1e-8 (matches Ash)
        embs = feats.numpy()                                 # (N, D) penultimate emb
        m = probs.shape[0]
        rng = np.random.RandomState(ctx.seed)

        emb_norms_square = np.sum(embs ** 2, axis=-1)
        max_inds = np.argmax(probs, axis=-1)                 # predicted class (pre sign-flip)
        probs = -1 * probs
        probs[np.arange(m), max_inds] += 1                   # onehot(pred) − softmax
        prob_norms_square = np.sum(probs ** 2, axis=-1)

        mu, D2 = None, None
        chosen, chosen_list = set(), []
        for _ in range(min(budget, m)):
            chosen, chosen_list, mu, D2 = init_centers(
                (probs, prob_norms_square), (embs, emb_norms_square),
                chosen, chosen_list, mu, D2, rng)
        return ctx.to_global(chosen_list), None
