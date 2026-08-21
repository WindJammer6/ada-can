"""
DiaNA sampler (selection-only) — faithful port of the official "Divide" selection
from "Divide and Adapt: Active Domain Adaptation via Customized Learning"
(Huang et al., CVPR 2023), repo GMM.query.

Pipeline (all on the FROZEN model, between phases — CAN training is untouched):
  1. embeddings/logits for source, target-labeled, target-unlabeled;
  2. class prototypes (source + target-labeled means) → topk_feat_pred → a
     prototype-fixed pseudo-label for each unlabeled target;
  3. per-sample CE loss (labeled vs true label; unlabeled vs prototype label),
     min-max normalized;
  4. split source+target-labeled into 4 categories by (confident: maxsoftmax>τ) ×
     (consistent: argmax==true): cc=3, ci=2, uc=1, ui=0;
  5. fit the semi-supervised ss_GaussianMixture (4 components) on the 1-D losses;
  6. SELECT top-`budget` unlabeled by P(ui) — uncertain-inconsistent.

DiaNA's training-side "Adapt" (the cc/uc self-training loaders) is dropped, per
our selection-only scope.

Hyperparameters: --diana-k-feat (32, ResNet-34), k_pred=num_classes, --diana-conf-thred
(τ=0.95), --diana-beta (0.5), --diana-gmm-iters (20), --diana-gmm-tol (0.1).
"""
import numpy as np
import torch
import torch.nn.functional as F

from ada_can.samplers.base import BaseSampler
from ada_can.samplers._diana_ref import ss_GaussianMixture, topk_feat_pred


class DianaSampler(BaseSampler):
    name = 'diana'
    display_name = 'DiaNA'

    def select(self, ctx, budget):
        C = ctx.num_classes
        args = ctx.args
        k_feat = getattr(args, 'diana_k_feat', 32)
        tau = getattr(args, 'diana_conf_thred', 0.95)
        beta = getattr(args, 'diana_beta', 0.5)
        tol = getattr(args, 'diana_gmm_tol', 0.1)
        max_iter = getattr(args, 'diana_gmm_iters', 20)

        # ── 1. frozen-model embeddings/logits ────────────────────────────────
        src_logits, src_emb, src_lab = ctx.source_logits_features()      # (Ns,C),(Ns,D),(Ns,)
        tgtuns_logits, tgtuns_emb = ctx.pool_logits_features()           # (Nu,C),(Nu,D)
        tgts_logits, tgts_lab = ctx.labeled_target_logits()              # may be empty
        tgts_emb, _ = ctx.labeled_target_features()
        has_tgts = len(tgts_lab) > 0
        n_unl = tgtuns_logits.shape[0]

        # ── 2. class prototypes + prototype-fixed pseudo-labels ──────────────
        cls_prototypes = torch.zeros(C, src_emb.shape[1])
        for c in range(C):
            anchor = src_emb[src_lab == c]
            if has_tgts:
                e = tgts_emb[tgts_lab == c]
                if len(e) > 0:
                    anchor = torch.cat([anchor, e], dim=0)
            if len(anchor) > 0:
                cls_prototypes[c] = anchor.mean(dim=0)
        tgtuns_topkLabel = topk_feat_pred(tgtuns_logits, tgtuns_emb, cls_prototypes,
                                          k_feat=k_feat, k_pred=C)

        # ── 3+4. build UST=[unlabeled, source, target-labeled]; 4-category split ─
        src_preds = src_logits.argmax(1)
        tgtuns_preds = tgtuns_logits.argmax(1)
        if has_tgts:
            tgts_preds = tgts_logits.argmax(1)
            UST_logits = torch.cat([tgtuns_logits, src_logits, tgts_logits], 0)
            UST_plab = torch.cat([tgtuns_preds, src_preds, tgts_preds], 0)   # predicted (pseudo)
            UST_label = torch.cat([tgtuns_preds, src_lab, tgts_lab], 0)      # pseudo(unl) / true(lab)
            ST_y = torch.cat([src_lab, tgts_lab], 0)                          # ground truth of labeled
        else:
            UST_logits = torch.cat([tgtuns_logits, src_logits], 0)
            UST_plab = torch.cat([tgtuns_preds, src_preds], 0)
            UST_label = torch.cat([tgtuns_preds, src_lab], 0)
            ST_y = src_lab

        ST_y = ST_y.numpy()
        UST_plab = UST_plab.numpy()
        UST_y = np.concatenate([-1 * np.ones(n_unl), ST_y])                  # GT, -1 where unknown

        UST_conf = F.softmax(UST_logits, dim=1).max(dim=1)[0].numpy()
        conf_index = np.where(UST_conf > tau)[0]
        # NOTE: repo uses strict '>' len(unlabeled) (a harmless off-by-one on the
        # first labeled sample) — replicated for faithfulness.
        ST_conf_index = conf_index[conf_index > n_unl]
        ST_uncertain_index = np.setdiff1d(np.arange(n_unl, len(UST_y)), ST_conf_index)

        ce_vs_label = F.cross_entropy(UST_logits, UST_label.long(), reduction='none').numpy()
        STci = ce_vs_label[ST_conf_index][UST_plab[ST_conf_index] != UST_y[ST_conf_index]]
        STcc = ce_vs_label[ST_conf_index][UST_plab[ST_conf_index] == UST_y[ST_conf_index]]
        STui = ce_vs_label[ST_uncertain_index][UST_plab[ST_uncertain_index] != UST_y[ST_uncertain_index]]
        STuc = ce_vs_label[ST_uncertain_index][UST_plab[ST_uncertain_index] == UST_y[ST_uncertain_index]]

        # unlabeled loss vs prototype label; labeled loss vs true label
        adapt_ploss = F.cross_entropy(tgtuns_logits, tgtuns_topkLabel.long(), reduction='none').numpy()
        ST_gt_loss = F.cross_entropy(UST_logits[n_unl:], UST_label[n_unl:].long(), reduction='none').numpy()
        UST_loss = np.concatenate([adapt_ploss, ST_gt_loss])
        U_loss = UST_loss[:n_unl]

        # ── min-max normalize by the UST_loss range (= repo) ─────────────────
        min_l, max_l = UST_loss.min(), UST_loss.max()
        span = (max_l - min_l) if (max_l - min_l) != 0 else 1.0
        def _n(a):
            return (a - min_l) / span
        x_labeled = np.concatenate([_n(STcc), _n(STci), _n(STuc), _n(STui)]).reshape(-1, 1)
        y_labeled = np.concatenate([3 * np.ones(len(STcc)), 2 * np.ones(len(STci)),
                                    np.ones(len(STuc)), np.zeros(len(STui))])
        x_unlabeled = _n(U_loss).reshape(-1, 1)

        print(f"  [DiaNA] category counts cc/ci/uc/ui = "
              f"{len(STcc)}/{len(STci)}/{len(STuc)}/{len(STui)}; "
              f"labeled={len(y_labeled)} unlabeled={len(x_unlabeled)}")

        # ── 5. fit the semi-supervised GMM ───────────────────────────────────
        gmm = ss_GaussianMixture()
        gmm.fit(x_labeled, y_labeled, x_unlabeled, beta=beta, tol=tol,
                max_iterations=max_iter, early_stop='True')
        proba = gmm.predict(x_unlabeled, proba=True)                        # (Nu, len(uniq))

        # ── 6. select top-budget unlabeled by P(ui = category 0) ─────────────
        # Robustness over the literal repo (which takes column 0): map to the
        # column whose category value is 0 (ui). Identical when ui is present.
        if 0.0 in gmm.uniq:
            ui_scores = proba[:, gmm.uniq.index(0.0)]
        else:
            ui_scores = x_unlabeled.ravel()   # ui category absent → highest-loss fallback
        local = list(ui_scores.argsort()[::-1][:budget])
        return ctx.to_global(local), None
