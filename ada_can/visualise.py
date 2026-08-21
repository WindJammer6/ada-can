"""
CLUE visualisation — matches CLUE paper (Figure 3) style.

Key design decisions:
  - Points coloured by MODEL'S PREDICTED CLASS (not ground truth)
  - Opacity encodes correctness: opaque = incorrect, transparent = correct
    (uses ground truth only for visualisation, not accessible to the model)
  - Point size encodes entropy: larger = more uncertain
  - Selected samples shown as image thumbnails with white border
  - K-Means cluster centres passed in directly from clue_select()
    (fixes the re-fitting bug — centroids are exactly the ones that drove selection)
  - No source domain points (not relevant for wafer map SSDA task)

Call signature changed: now receives cluster_centers from clue_select().

Now this file supports Random sampling too
"""

import os
import numpy as np
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import euclidean_distances
from PIL import Image as PILImage

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    'Center', 'Donut', 'Edge-Loc', 'Edge-Ring',
    'Loc', 'Random', 'Scratch', 'Near-full', 'None'
]

CLASS_COLOURS = [
    '#e6194b',  # Center      — red
    '#3cb44b',  # Donut       — green
    '#4363d8',  # Edge-Loc    — blue
    '#f58231',  # Edge-Ring   — orange
    '#911eb4',  # Loc         — purple
    '#42d4f4',  # Random      — cyan
    '#f032e6',  # Scratch     — magenta
    '#bfef45',  # Near-full   — lime
    '#a9a9a9',  # None        — grey
]


# ──────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ──────────────────────────────────────────────────────────────────────────────

def _get_embeddings_entropy_predictions(model, dataset, indices,
                                        num_classes, emb_dim,
                                        batch_size, softmax_temp):
    """
    For each sample in `indices`, returns:
      embeddings  (N, emb_dim)  — bottleneck f_t (512-dim)
      entropy     (N,)          — H(softmax(logits / T))
      pred_class  (N,)          — argmax predicted class index
      pred_conf   (N,)          — max softmax probability
    """
    subset = Subset(dataset, list(indices))
    loader = DataLoader(subset, batch_size=batch_size,
                        shuffle=False, num_workers=4, drop_last=False)

    model.eval()
    N          = len(subset)
    all_logits = torch.zeros(N, num_classes)
    all_emb    = torch.zeros(N, emb_dim)

    ptr = 0
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            logits, emb = model(images, with_emb=True)
            bsz = logits.shape[0]
            all_logits[ptr:ptr + bsz] = logits.cpu()
            all_emb[ptr:ptr + bsz]    = emb.cpu()
            ptr += bsz

    probs      = torch.softmax(all_logits / softmax_temp, dim=1) + 1e-8
    entropy    = -(probs * torch.log(probs)).sum(dim=1).numpy()
    pred_conf, pred_class = torch.softmax(all_logits, dim=1).max(dim=1)

    return (all_emb.numpy(),
            entropy,
            pred_class.numpy().astype(int),
            pred_conf.numpy())


# ──────────────────────────────────────────────────────────────────────────────
# t-SNE
# ──────────────────────────────────────────────────────────────────────────────

def _fit_tsne(embeddings, perplexity=30, random_state=42):
    """
    Reduce (N, emb_dim) → (N, 2).
    perplexity auto-capped at N-1.
    """
    n          = embeddings.shape[0]
    perplexity = min(perplexity, n - 1)
    tsne = TSNE(n_components=2,
                perplexity=perplexity,
                random_state=random_state,
                max_iter=1000)
    return tsne.fit_transform(embeddings)


# ──────────────────────────────────────────────────────────────────────────────
# Subsampling
# ──────────────────────────────────────────────────────────────────────────────

def _subsample_pool(available_indices, new_selected_indices,
                    max_background=2000, random_state=42):
    """
    Always keep all selected samples (appended at the end).
    Subsample background to max_background for t-SNE speed.

    Returns:
        combined   (np.array) — background indices then selected indices
        n_bg       (int)      — number of background indices kept
    """
    selected_set = set(new_selected_indices)
    background   = np.array([i for i in available_indices
                              if i not in selected_set])

    rng = np.random.RandomState(random_state)
    if len(background) > max_background:
        background = rng.choice(background, max_background, replace=False)
        background = np.sort(background)

    combined = np.concatenate([background, np.array(new_selected_indices)])
    return combined, len(background)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def visualise_sampling_round(
        model,
        unlabeled_dataset_plain,
        raw_images,
        true_labels,
        new_selected_indices,
        previously_selected_indices,
        cluster_centers,
        round_idx,
        num_classes,
        class_names=None,
        emb_dim=512,
        batch_size=128,
        softmax_temp=1.0,
        save_dir='plots/sampling_rounds',
        tsne_perplexity=30,
        max_background=2000,
        thumbnail_zoom=0.55,
        thumbnail_size=40,
        strategy_name='CLUE',
):
    """
    Produce and save one t-SNE visualisation for an active sampling round.

    Parameters
    ----------
    model                       : CAN ImageClassifier (set to eval internally)
    unlabeled_dataset_plain     : full unlabeled pool, no augmentation
    raw_images                  : raw uint8 numpy array (N_pool, H, W) or (N_pool, H, W, C)
    true_labels                 : ground-truth labels (N_pool,) — used ONLY for
                                  correct/incorrect opacity, not shown in legend
    new_selected_indices : list — indices chosen by the sampling strategy this round
    previously_selected_indices : list — indices chosen in all prior rounds
    cluster_centers             : np.array or None
                                  K-Means centroids for CLUE; None for random sampling.
    round_idx                   : 0-based round index
    num_classes                 : number of classes
    class_names                 : list of class name strings
    emb_dim                     : bottleneck embedding dimension (512)
    batch_size                  : inference batch size
    softmax_temp                : entropy temperature (match clue_select)
    save_dir                    : directory for output PNGs
    tsne_perplexity             : t-SNE perplexity (auto-capped)
    max_background              : max background points for t-SNE (speed)
    thumbnail_zoom              : scaling factor for wafer image thumbnails
    thumbnail_size              : thumbnail pixel size before embedding
    """
    os.makedirs(save_dir, exist_ok=True)
    if class_names is None:
        class_names = CLASS_NAMES

    round_num = round_idx + 1
    n_new     = len(new_selected_indices)

    # ── Index bookkeeping ─────────────────────────────────────────────────────
    all_pool_indices   = np.arange(len(unlabeled_dataset_plain))
    all_labeled_so_far = set(previously_selected_indices) | set(new_selected_indices)

    # Available = pool minus anything labeled in any round (including this one)
    available_indices = np.array(
        [i for i in all_pool_indices if i not in all_labeled_so_far])

    # Subsample background, always keep all newly selected
    viz_indices, n_bg = _subsample_pool(
        available_indices, new_selected_indices,
        max_background=max_background)

    print(f"[Visualise {strategy_name} Round {round_num}] "
          f"Inference on {len(viz_indices)} points "
          f"({n_bg} background + {n_new} selected) ...")

    # ── Inference ─────────────────────────────────────────────────────────────
    embeddings, entropy, pred_class, pred_conf = \
        _get_embeddings_entropy_predictions(
            model, unlabeled_dataset_plain, viz_indices,
            num_classes, emb_dim, batch_size, softmax_temp)

    # Split: background = first n_bg, selected = last n_new
    emb_bg      = embeddings[:n_bg]
    emb_sel     = embeddings[n_bg:]
    entropy_bg  = entropy[:n_bg]
    entropy_sel = entropy[n_bg:]
    pred_bg     = pred_class[:n_bg]
    pred_sel    = pred_class[n_bg:]

    true_bg  = true_labels[viz_indices[:n_bg]]
    true_sel = true_labels[np.array(new_selected_indices)]

    # ── t-SNE ─────────────────────────────────────────────────────────────────
    print(f"[Visualise {strategy_name} Round {round_num}] Running t-SNE on "
          f"{len(viz_indices)} points ...")
    tsne_2d = _fit_tsne(embeddings, perplexity=tsne_perplexity)

    tsne_bg       = tsne_2d[:n_bg]
    tsne_sel      = tsne_2d[n_bg:]

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(15, 11))
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#1a1a2e')

    # ── 1. Background unlabeled points ────────────────────────────────────────
    # Colour  = PREDICTED class (not ground truth — model has no label access)
    # Opacity = incorrect prediction → opaque (0.85)
    #           correct prediction   → transparent (0.20)
    #           (opacity uses ground truth for visualisation only)
    # Size    = proportional to entropy

    e_min, e_max = entropy_bg.min(), entropy_bg.max()
    sizes = 15 + 100 * (entropy_bg - e_min) / (e_max - e_min + 1e-8)

    correct_mask   = (pred_bg == true_bg)
    incorrect_mask = ~correct_mask

    for cls in range(num_classes):
        colour = CLASS_COLOURS[cls]

        # Incorrect predictions — larger, opaque (model is wrong and uncertain)
        mask = (pred_bg == cls) & incorrect_mask
        if mask.sum() > 0:
            ax.scatter(
                tsne_bg[mask, 0], tsne_bg[mask, 1],
                c=colour, s=sizes[mask] * 1.4,
                alpha=0.85, linewidths=0, zorder=2)

        # Correct predictions — smaller, transparent (model already handles these)
        mask = (pred_bg == cls) & correct_mask
        if mask.sum() > 0:
            ax.scatter(
                tsne_bg[mask, 0], tsne_bg[mask, 1],
                c=colour, s=sizes[mask] * 0.6,
                alpha=0.20, linewidths=0, zorder=2)

    # ── 2. Cluster centroids — white X ───────────────────────────────────────
    # These are the EXACT centroids from clue_select(), not re-fitted.
    tsne_centroids = None
    if cluster_centers is not None and len(cluster_centers) > 0:
        dists_cent = euclidean_distances(cluster_centers, embeddings)
        centroid_nn = dists_cent.argmin(axis=1)
        tsne_centroids = tsne_2d[centroid_nn]

        ax.scatter(
            tsne_centroids[:, 0], tsne_centroids[:, 1],
            marker='x', s=200, c='white',
            linewidths=2.5, alpha=1.0, zorder=5)

    # ── 3. Selected samples — white dot + thumbnail ───────────────────────────
    # White dot marks the exact selected point.
    # Thumbnail shows the actual wafer map image.
    # Label shows PREDICTED class (not ground truth).
    for i, (sel_idx, (tx, ty)) in enumerate(
            zip(new_selected_indices, tsne_sel)):

        # White dot at exact embedding location
        ax.scatter(tx, ty, marker='o', s=120,
                   c='white', edgecolors='white',
                   linewidths=1.5, zorder=6, alpha=1.0)

        # Load and resize raw wafer image
        raw_img = raw_images[sel_idx]
        pil     = PILImage.fromarray(raw_img.astype(np.uint8))
        pil     = pil.resize((thumbnail_size, thumbnail_size),
                              PILImage.NEAREST)
        img_arr = np.array(pil)
        if img_arr.ndim == 2:
            img_arr = np.stack([img_arr] * 3, axis=-1)

        # Offset thumbnails in a circular pattern to reduce overlap
        angle  = (i / n_new) * 2 * np.pi
        radius = thumbnail_size * thumbnail_zoom * 2.5 + 10
        ox     = radius * np.cos(angle) * 1.8
        oy     = radius * np.sin(angle) * 1.4

        imagebox             = OffsetImage(img_arr, zoom=thumbnail_zoom)
        imagebox.image.axes  = ax
        ab = AnnotationBbox(
            imagebox,
            (tx, ty),
            xybox=(ox, oy),
            xycoords='data',
            boxcoords='offset points',
            pad=0.2,
            bboxprops=dict(
                edgecolor='white', linewidth=2.0,
                facecolor='#1a1a2e', alpha=0.9,
                boxstyle='square,pad=0.15'),
            arrowprops=dict(
                arrowstyle='-', color='white',
                lw=0.8, alpha=0.6),
            zorder=7)
        ax.add_artist(ab)

        # Predicted class label beneath thumbnail
        pred_name = (class_names[pred_sel[i]]
                     if pred_sel[i] < len(class_names)
                     else str(pred_sel[i]))
        ax.annotate(
            pred_name,
            xy=(tx, ty),
            xytext=(ox, oy - thumbnail_size * thumbnail_zoom - 2),
            textcoords='offset points',
            fontsize=6.5, color='white',
            ha='center', va='top', fontweight='bold',
            path_effects=[pe.withStroke(linewidth=1.5,
                                        foreground='#1a1a2e')],
            zorder=8)

    # ── 4. Legend ─────────────────────────────────────────────────────────────
    selected_label = (
        'Selected (nearest to centroid)'
        if cluster_centers is not None and len(cluster_centers) > 0
        else 'Selected (random sample)'
    )

    legend_elements = [
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor=CLASS_COLOURS[c],
            markersize=9, alpha=0.85,
            label=f'{class_names[c]}')
        for c in range(num_classes)
    ] + [
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor='white', markersize=9,
            label=selected_label),
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor='#888888',
            markersize=9, alpha=0.85,
            label='Incorrect prediction (opaque)'),
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor='#888888',
            markersize=7, alpha=0.20,
            label='Correct prediction (transparent)'),
        Line2D([0], [0], marker='o', color='w',
            markerfacecolor='#888888',
            markersize=6,
            label='Larger = higher entropy'),
    ]

    if cluster_centers is not None and len(cluster_centers) > 0:
        legend_elements.append(
            Line2D([0], [0], marker='x', color='white',
                markersize=10, markeredgewidth=2.5,
                label='Cluster centroid (K-Means, entropy-weighted)')
        )

    ax.legend(
        handles=legend_elements,
        loc='lower left', fontsize=7.5,
        framealpha=0.35, facecolor='#1a1a2e',
        edgecolor='#666666', labelcolor='white',
        ncol=2, columnspacing=0.8)

    # ── 5. Predicted class distribution of selected samples ───────────────────
    pred_sel_names = [class_names[p] if p < len(class_names) else str(p)
                      for p in pred_sel]
    pred_dist = Counter(pred_sel_names)
    dist_str  = '  '.join(f'{k}:{v}' for k, v in sorted(pred_dist.items()))
    ax.text(0.01, 0.99,
            f'Predicted classes of selected: {dist_str}',
            transform=ax.transAxes,
            fontsize=7.5, color='#cccccc', va='top',
            path_effects=[pe.withStroke(linewidth=1,
                                        foreground='#1a1a2e')])

    # ── 6. Title and axes ─────────────────────────────────────────────────────
    if cluster_centers is not None and len(cluster_centers) > 0:
        method_desc = 'K-Means weighted by prediction entropy'
    else:
        method_desc = 'Uniform random selection from available unlabeled pool'

    ax.set_title(
        f'{strategy_name} Active Selection — Round {round_num}\n'
        f't-SNE of bottleneck embeddings  |  '
        f'{method_desc}  |  '
        f'{n_new} selected  |  {len(all_labeled_so_far)} cumulative labeled\n'
        f'Colour = predicted class   '
        f'Opaque = incorrect prediction   '
        f'Transparent = correct prediction',
        color='white', fontsize=10, pad=10)

    ax.set_xlabel('t-SNE dim 1', color='#cccccc', fontsize=10)
    ax.set_ylabel('t-SNE dim 2', color='#cccccc', fontsize=10)
    ax.tick_params(colors='#666666')
    for spine in ax.spines.values():
        spine.set_edgecolor('#333333')

    plt.tight_layout()
    strategy_slug = strategy_name.lower().replace(' ', '_')
    save_path = os.path.join(save_dir, f'{strategy_slug}_round_{round_num:02d}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Visualise {strategy_name} Round {round_num}] Saved → {save_path}")
    return save_path