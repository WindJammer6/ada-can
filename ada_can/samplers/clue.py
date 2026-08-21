"""
CLUE sampler (Clustering Uncertainty-weighted Embeddings).

get_embeddings + clue_select are ported VERBATIM from
self_training_clue/clue_sampler.py. The ClueSampler wrapper calls clue_select
argument-for-argument exactly as the monolith did, so behaviour (and the global
RNG draw from its internal DataLoader + the isolated KMeans random_state=1234)
is bit-identical to the monolith.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from torch.utils.data import DataLoader

from ada_can.samplers.base import BaseSampler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_embeddings(model, loader, num_classes, emb_dim=512):
    """
    Run inference and collect logits + penultimate bottleneck embeddings.
    """
    model.eval()
    all_logits = torch.zeros(len(loader.dataset), num_classes)
    all_embeddings = torch.zeros(len(loader.dataset), emb_dim)

    idx = 0
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            logits, emb = model(images, with_emb=True)
            bsz = logits.shape[0]
            all_logits[idx:idx + bsz] = logits.cpu()
            all_embeddings[idx:idx + bsz] = emb.cpu()
            idx += bsz

    return all_logits, all_embeddings


def clue_select(model, unlabeled_dataset, n, num_classes,
                already_labeled_indices=None,
                emb_dim=512, batch_size=128, softmax_temp=1.0,
                weighted=True):
    """
    Run one round of CLUE selection from the unlabeled pool,
    excluding any samples already labeled in previous rounds.
    """
    if already_labeled_indices is None:
        already_labeled_indices = []

    already_labeled_set = set(already_labeled_indices)

    # Indices of samples still available for selection
    all_indices = np.arange(len(unlabeled_dataset))
    available_indices = np.array(
        [i for i in all_indices if i not in already_labeled_set]
    )

    # Build a loader over only the available (still-unlabeled) samples
    available_subset = torch.utils.data.Subset(unlabeled_dataset, available_indices)
    loader = DataLoader(
        available_subset,
        batch_size=batch_size,
        shuffle=False,       # must be sequential — indices must stay meaningful
        num_workers=4,
        drop_last=False
    )

    # Step 1: Extract logits and embeddings for available samples only
    logits, embeddings = get_embeddings(model, loader, num_classes, emb_dim)

    # Step 2: Compute entropy (uncertainty) from temperature-scaled softmax
    scores = nn.Softmax(dim=1)(logits / softmax_temp)
    scores = scores + 1e-8
    entropy = -(scores * torch.log(scores)).sum(dim=1).numpy()  # (N_available,)

    embeddings_np = embeddings.numpy()  # (N_available, emb_dim)

    # Step 3: Weighted K-Means over available embeddings
    # weighted=True  -> CLUE (uncertainty-weighted k-means, Prabhu et al. 2021)
    # weighted=False -> plain k-means diversity baseline (Zhdanov 2019):
    #                   identical clustering and nearest-to-centroid selection,
    #                   uniform sample weights. The ONLY difference is this line.
    km = KMeans(n_clusters=n, random_state=1234, n_init=10)
    km.fit(embeddings_np, sample_weight=entropy if weighted else None)

    dists      = euclidean_distances(km.cluster_centers_, embeddings_np)
    sorted_idxs = dists.argsort(axis=1)

    selected_local = []
    col = 0
    remaining = n
    while remaining > 0:
        candidates = list(sorted_idxs[:, col][:remaining])
        selected_local.extend(candidates)
        selected_local = list(set(selected_local))
        remaining = n - len(selected_local)
        col += 1

    new_selected = available_indices[selected_local].tolist()

    return new_selected, km.cluster_centers_


class ClueSampler(BaseSampler):
    name = 'clue'
    display_name = 'CLUE'

    def select(self, ctx, budget):
        new_indices, cluster_centers = clue_select(
            model=ctx.model,
            unlabeled_dataset=ctx.pool_plain,
            n=budget,
            num_classes=ctx.num_classes,
            already_labeled_indices=ctx.already_labeled_indices,
            emb_dim=ctx.args.bottleneck_dim,
            batch_size=ctx.args.batch_size,
            softmax_temp=ctx.args.softmax_t,
        )
        return new_indices, cluster_centers
