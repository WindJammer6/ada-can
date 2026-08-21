"""
K-means diversity sampler (Zhdanov, Diverse mini-batch Active Learning, 2019).

Clusters the unlabeled pool into k = budget clusters in the current CAN embedding
space and selects the sample nearest each centroid. Implemented as CLUE with
uniform sample weights, so the K-means / CLUE comparison isolates exactly the
uncertainty-weighting term: identical embeddings, clustering algorithm, random
state, n_init, and centroid-collision resolution.
"""
from ada_can.samplers.base import BaseSampler
from ada_can.samplers.clue import clue_select


class KMeansSampler(BaseSampler):
    name = 'kmeans'
    display_name = 'K-means'

    def select(self, ctx, budget):
        new_indices, centers = clue_select(
            model=ctx.model,
            unlabeled_dataset=ctx.pool_plain,
            n=budget,
            num_classes=ctx.num_classes,
            already_labeled_indices=ctx.already_labeled_indices,
            emb_dim=ctx.args.bottleneck_dim,
            batch_size=ctx.args.batch_size,
            softmax_temp=ctx.args.softmax_t,
            weighted=False,
        )
        return new_indices, centers
