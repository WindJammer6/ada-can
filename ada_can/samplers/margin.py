"""
Margin sampler (uncertainty baseline).

Selects the budget pool samples with the smallest top1-top2 softmax gap, i.e.
those closest to a decision boundary. Score is the negated margin so that higher
means more informative, matching the convention of the other samplers.
"""
from ada_can.samplers.base import BaseSampler, finalize_selection


class MarginSampler(BaseSampler):
    name = 'margin'
    display_name = 'Margin'

    def select(self, ctx, budget):
        probs = ctx.pool_probs(T=1.0)
        top2 = probs.topk(2, dim=1).values              # (N, 2)
        score = -(top2[:, 0] - top2[:, 1]).numpy()      # small gap -> high score
        local = finalize_selection(ctx, score, budget)
        return ctx.to_global(local), None
