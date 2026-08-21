"""
CoreSet sampler (Sener & Savarese, 2018) - labeled-seeded greedy k-center.

Each pick maximises the minimum distance to the union of the already-labeled set
and the picks made so far, so selections complement existing labels rather than
re-covering them. Falls back to unseeded k-center when no target labels exist.
"""
from ada_can.samplers.base import BaseSampler
from ada_can.samplers._geometry import _coreset_order, _kcenter_order

class CoresetSampler(BaseSampler):
    """Standalone CoreSet (labeled-seeded greedy k-center over the full pool).
    Ignores all score_* flags, so it can serve as one round of a per-round
    schedule while a differently-configured `score` round runs in another."""
    name = 'coreset'
    display_name = 'coreset'

    def select(self, ctx, budget):
        _, feats = ctx.pool_logits_features()
        lab_feats, _ = ctx.labeled_target_features()
        pf = feats.to(ctx.device)
        if len(lab_feats) > 0:
            rows = _coreset_order(pf, lab_feats.to(ctx.device), budget)
        else:
            rows = _kcenter_order(pf, 0, budget)
        print(f"  [CORESET] {len(rows)} picks (labeled seeds={len(lab_feats)})")
        return ctx.to_global(rows), None
