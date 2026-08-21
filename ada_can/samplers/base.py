"""
Sampler interface for ADA-CAN.

A sampler is a pure *selection function* evaluated on the frozen model between
training phases: ``select(ctx, budget) -> (new_global_indices, overlay_points)``.
It never touches CAN's training loop (the CAL mechanism), so every ADA method
can be compared under identical CAN training.

SamplerContext provides lazy, cached access to selection-time state. Constructing
it does NOTHING (no forward pass, no RNG) — the legacy CLUE/Random samplers never
touch the cached extractors, which is what keeps them bit-identical to the
monolith. New samplers pull only what they need via the cached helpers.
"""
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


class SamplerContext:
    def __init__(self, *, model, pool_plain, already_labeled_indices, num_classes,
                 args, device, round_idx, seed_base,
                 labeled_init_plain=None, source_eval_dataset=None,
                 target_unl_labels=None, thresholding_module=None,
                 readiness_state=None, pool_aug=None, val_state=None,
                 true_labeled_indices=None):
        self.model = model
        self.pool_plain = pool_plain
        self.already_labeled_indices = list(already_labeled_indices)
        self.num_classes = num_classes
        self.args = args
        self.device = device
        self.round_idx = round_idx
        self._seed_base = seed_base                 # the split_seed (sampling RNG knob)
        self.labeled_init_plain = labeled_init_plain
        self.source_eval_dataset = source_eval_dataset
        self.target_unl_labels = target_unl_labels
        self.thresholding_module = thresholding_module
        self.readiness_state = readiness_state
        self.pool_aug = pool_aug
        self.val_state = val_state
        # already_labeled_indices doubles as the *exclusion* list (it may carry
        # out-of-cap pool indices when --select-pool-cap is active). The genuinely
        # labelled target samples are tracked separately so that
        # labeled_target_features() is not corrupted by the cap.
        self.true_labeled_indices = (list(already_labeled_indices)
                                     if true_labeled_indices is None
                                     else list(true_labeled_indices))

        self._available = None
        self._pool_lf = None                        # cached (logits, features)
        self._labeled_tf = None                     # cached (features, labels)
        self._source_f = None                       # cached (features, labels)
        # set by LAMDA's wo_plbl herding: local indices (into the available pool)
        # of the confident pseudo-label set used by the LDM estimate. None for
        # other samplers → ldm.py falls back to its top-confidence estimate.
        self.ldm_pseudo_indices = None

    # ── seeds & index bookkeeping ────────────────────────────────────────────
    @property
    def seed(self):
        base = self._seed_base if self._seed_base is not None else 0
        return base + self.round_idx

    @property
    def available_indices(self):
        if self._available is None:
            already = set(self.already_labeled_indices)
            all_idx = np.arange(len(self.pool_plain))
            self._available = np.array([i for i in all_idx if i not in already])
        return self._available

    def to_global(self, local_idxs):
        return self.available_indices[np.asarray(local_idxs, dtype=int)].tolist()

    # ── feature/logit extraction (lazy, cached) ──────────────────────────────
    def _extract(self, dataset, indices):
        """Run a plain forward pass over Subset(dataset, indices); return
        (logits (N,C), features (N,D), labels (N,)) as cpu tensors. shuffle=False,
        mirroring CLUE's get_embeddings extraction loop."""
        subset = Subset(dataset, list(indices))
        loader = DataLoader(subset, batch_size=self.args.batch_size,
                            shuffle=False, num_workers=4, drop_last=False)
        self.model.eval()
        n = len(subset)
        all_logits = torch.zeros(n, self.num_classes)
        all_emb = torch.zeros(n, self.args.bottleneck_dim)
        all_lab = torch.zeros(n, dtype=torch.long)
        ptr = 0
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                logits, emb = self.model(images, with_emb=True)
                bsz = logits.shape[0]
                all_logits[ptr:ptr + bsz] = logits.cpu()
                all_emb[ptr:ptr + bsz] = emb.cpu()
                all_lab[ptr:ptr + bsz] = labels
                ptr += bsz
        return all_logits, all_emb, all_lab

    def pool_logits_features(self):
        """(logits, features) over the available (still-unlabeled) pool."""
        if self._pool_lf is None:
            logits, emb, _ = self._extract(self.pool_plain, self.available_indices)
            self._pool_lf = (logits, emb)
        return self._pool_lf

    def pool_probs(self, T=1.0):
        logits, _ = self.pool_logits_features()
        return torch.softmax(logits / T, dim=1) + 1e-8

    def pool_entropy(self, T=1.0):
        p = self.pool_probs(T)
        return -(p * torch.log(p)).sum(dim=1).numpy()

    def pool_threshold_margin(self):
        """(N,) per-pool (thr[pred] - conf) under CAN's dynamic per-class threshold,
        computed NON-DESTRUCTIVELY. Positive => below threshold => CAN's self-training
        cannot pseudo-label it (un-learnable). Used by the canda sampler."""
        logits, _ = self.pool_logits_features()
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        mod = getattr(self, 'thresholding_module', None)
        if mod is None:
            thr = torch.empty(self.num_classes)
            for c in range(self.num_classes):
                m = pred == c
                thr[c] = conf[m].mean() if bool(m.any()) else conf.mean()
            return (thr[pred] - conf).cpu().numpy()
        static_snap = None if mod.static is None else mod.static.clone()
        thr_snap = mod.threshold.clone()
        try:
            out = mod.get_threshold(conf.to(mod.device), pred.to(mod.device), warmup=False)
            thr = out['threshold'].detach().to(mod.device)
            margin = thr[pred.to(mod.device)] - conf.to(mod.device)
            return margin.detach().cpu().numpy()
        finally:
            mod.static = static_snap
            mod.threshold = thr_snap

    def _labeled_target_all(self):
        """(logits, features, labels) over initial-labeled-target ∪
        previously-selected pool samples, all under the plain transform. May be
        empty. Cached."""
        if self._labeled_tf is None:
            logits_list, feats_list, labs_list = [], [], []
            if self.labeled_init_plain is not None and len(self.labeled_init_plain) > 0:
                lo, emb, lab = self._extract(
                    self.labeled_init_plain, np.arange(len(self.labeled_init_plain)))
                logits_list.append(lo); feats_list.append(emb); labs_list.append(lab)
            if len(self.true_labeled_indices) > 0:
                lo, emb, lab = self._extract(
                    self.pool_plain, np.array(self.true_labeled_indices, dtype=int))
                logits_list.append(lo); feats_list.append(emb); labs_list.append(lab)
            if feats_list:
                self._labeled_tf = (torch.cat(logits_list, 0),
                                    torch.cat(feats_list, 0),
                                    torch.cat(labs_list, 0))
            else:
                self._labeled_tf = (torch.zeros(0, self.num_classes),
                                    torch.zeros(0, self.args.bottleneck_dim),
                                    torch.zeros(0, dtype=torch.long))
        return self._labeled_tf

    def labeled_target_features(self):
        """(features, labels) over the labeled target set. May be empty."""
        _, feats, lab = self._labeled_target_all()
        return feats, lab

    def labeled_target_logits(self):
        """(logits, labels) over the labeled target set. May be empty."""
        lo, _, lab = self._labeled_target_all()
        return lo, lab

    def _source_all(self):
        """(logits, features, labels) over the (class-balanced) source eval subset. Cached."""
        if self._source_f is None:
            lo, emb, lab = self._extract(
                self.source_eval_dataset, np.arange(len(self.source_eval_dataset)))
            self._source_f = (lo, emb, lab)
        return self._source_f

    def source_features(self):
        """(features, labels) over the source eval subset."""
        _, emb, lab = self._source_all()
        return emb, lab

    def source_logits_features(self):
        """(logits, features, labels) over the source eval subset."""
        return self._source_all()


def finalize_selection(ctx, scores, budget):
    """
    Turn a per-pool-sample desirability score (higher = more desirable) into the
    top-`budget` LOCAL indices (stable order). `scores` must be aligned with
    ctx.available_indices order.
    """
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind='stable')
    return list(order[:budget])


class BaseSampler(ABC):
    name = None
    display_name = None

    @abstractmethod
    def select(self, ctx: SamplerContext, budget: int):
        """Return (new_global_indices: list[int], overlay_points: np.ndarray | None)."""
        raise NotImplementedError
