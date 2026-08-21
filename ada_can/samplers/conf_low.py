"""
Least-confident sampler (uncertainty baseline).

Replaces the v2/v3 invocation `--sampling-strategy score --score-terms conf_low
--score-balanced off --score-diversity none`. Score is the negated maximum
softmax probability, min-max normalised exactly as score.py did; the normalisation
is monotone so it cannot change the ranking, and is kept only so the code path
matches the recorded runs term for term.
"""
from ada_can.samplers.base import BaseSampler, finalize_selection
from ada_can.samplers._geometry import _minmax


class ConfLowSampler(BaseSampler):
    name = 'conf_low'
    display_name = 'LeastConfident'

    def select(self, ctx, budget):
        probs = ctx.pool_probs(T=1.0)
        score = _minmax(-probs.max(dim=1).values.numpy())
        local = finalize_selection(ctx, score, budget)
        return ctx.to_global(local), None
