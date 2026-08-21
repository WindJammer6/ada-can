"""
Entropy sampler (uncertainty baseline).

Selects the budget unlabeled-pool samples with the highest predictive entropy
H(softmax(logits)). Selection-only; CAN training is untouched. Honors the
cross-cutting --class-balanced-query flag.
"""
from ada_can.samplers.base import BaseSampler, finalize_selection


class EntropySampler(BaseSampler):
    name = 'entropy'
    display_name = 'Entropy'

    def select(self, ctx, budget):
        entropy = ctx.pool_entropy(T=1.0)          # (N_available,), same 1e-8 guard as CLUE
        local = finalize_selection(ctx, entropy, budget)
        return ctx.to_global(local), None
