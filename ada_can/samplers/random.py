"""
Random sampler (uniform baseline).

random_select is ported VERBATIM from self_training_clue/random_sampler.py. The
RandomQuerySampler wrapper passes ctx.seed = (split_seed or 0) + round_idx; since
--split-seed defaults to --seed, this equals the monolith's
(args.seed or 0) + round_idx for default runs, so it is bit-identical there.
"""
import numpy as np

from ada_can.samplers.base import BaseSampler


def random_select(unlabeled_dataset, n, already_labeled_indices=None, seed=0):
    """
    Randomly select n samples from the currently available unlabeled pool.

    Returns
    -------
    selected_indices : list[int]
        Indices in the unlabeled_dataset index space.
    cluster_centers : None
        Returned for interface compatibility with clue_select().
    """
    if already_labeled_indices is None:
        already_labeled_indices = []

    all_indices = np.arange(len(unlabeled_dataset))
    already_labeled_indices = set(already_labeled_indices)

    available_indices = np.array(
        [i for i in all_indices if i not in already_labeled_indices],
        dtype=int
    )

    if len(available_indices) == 0:
        return [], None

    n = min(n, len(available_indices))

    rng = np.random.RandomState(seed)
    selected = rng.choice(available_indices, size=n, replace=False)
    selected = np.sort(selected)

    return selected.tolist(), None


class RandomQuerySampler(BaseSampler):
    name = 'random'
    display_name = 'Random'

    def select(self, ctx, budget):
        new_indices, _ = random_select(
            unlabeled_dataset=ctx.pool_plain,
            n=budget,
            already_labeled_indices=ctx.already_labeled_indices,
            seed=ctx.seed,
        )
        return new_indices, None
