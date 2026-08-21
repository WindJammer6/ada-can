"""
Unlabelled-pool k-center sampler ("pure diversity").

Replaces the v2/v3 invocation `--sampling-strategy score --score-terms ""
--score-diversity kcenter`. With no score terms, score.py fell through to
`cand = list(range(N)); seed = 0`, i.e. greedy farthest-point over the WHOLE
available pool starting from pool index 0.

The seed of 0 is load-bearing: the entire greedy chain is determined by it, so
seeding anywhere else (random, densest point, labelled centroid) would produce a
different sampler under the same name.

Unlike CoreSet this is UNSEEDED by the labelled set: it spreads the queried batch
within the pool without asking what the existing labels already cover.
"""
from ada_can.samplers.base import BaseSampler
from ada_can.samplers._geometry import _kcenter_order


class KCenterSampler(BaseSampler):
    name = 'kcenter'
    display_name = 'k-center(pool)'

    def select(self, ctx, budget):
        _, feats = ctx.pool_logits_features()
        rows = _kcenter_order(feats.to(ctx.device), 0, budget)
        print(f"  [KCENTER] {len(rows)} picks (unseeded, pool={feats.shape[0]})")
        return ctx.to_global(rows), None
