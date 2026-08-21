"""
LAMDA sampler (selection-only) — faithful port of the official repo's MMD
kernel-herding prototype selection ("Combating Label Distribution Shift for
Active Domain Adaptation", Hwang et al., ECCV 2022).

Selection = greedy MMD herding (the repo's select_prototypes_wo_plbl): herd
prototypes whose feature distribution matches the full target pool, spending the
oracle budget on the UNCERTAIN prototypes while diverting confident ones (gap>Δ,
capped at nplbl_ceil = 2·round·budget) to a pseudo-label set used only by the LDM
estimate (train.py). The labeled/oracle set size stays = `budget`. We drop only
LAMDA's training-side pieces (cosine classifier τ=0.1, and we do not train on the
pseudo-labeled prototypes — the repo doesn't either), leaving CAN training untouched.

Kernel: K(a,b) = exp(-γ‖a-b‖²) with γ = 1/feature_dim — the paper's rule (1/2048
for their ResNet-50's 2048-d features, 1/512 for our 512-d CAN bottleneck
features; matches the repo's default_gamma = 1/X.shape[1]). Computed via chunked
torch.cdist so it is exact on the forward pool and memory-safe on the 172k reverse
pool (the full N×N kernel is never materialized).

Greedy score per candidate j (identical argmax to the repo):
    colsum[j] − s2[j],  colsum = 2·Σ_i K[i,j]/n  (incl. self-kernel = 1),
    s2 = (2·Σ_{s∈sel} K[s,j] + 1) / (|sel|+1);  first step subtracts the diagonal.

Selection: --lamda-selection herding (default, MMD) | entropy (pure uncertainty).
Label-distribution matching (LAMDA's source re-weighting) is the separate,
cross-cutting --ldm option applied in train.py — it is NOT part of selection.
"""
import torch

from ada_can.samplers.base import BaseSampler, finalize_selection


def _rbf_rows(a, b, gamma):
    """exp(-gamma * ||a-b||^2) for a (na,D), b (nb,D) -> (na, nb)."""
    d2 = torch.cdist(a, b).pow_(2)
    return torch.exp(d2.mul_(-gamma))


def _colsum(feats, gamma, chunk=2048):
    """colsum[j] = 2 * Σ_i K[i,j] / n  (includes the self term K[j,j]=1),
    via chunked rows so the N×N kernel is never stored at once."""
    n = feats.shape[0]
    rowsum = torch.empty(n, device=feats.device, dtype=feats.dtype)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        K = _rbf_rows(feats[s:e], feats, gamma)        # (chunk, n)
        rowsum[s:e] = K.sum(dim=1)
    return 2.0 * rowsum / n


def mmd_herding(feats, gamma, num_prototypes):
    """Faithful port of the repo's select_prototypes(K, num_prototypes).
    feats: (N, D) torch tensor of raw features. Returns local indices in
    selection order."""
    n = feats.shape[0]
    num_prototypes = min(num_prototypes, n)
    device = feats.device
    colsum = _colsum(feats, gamma)                     # (N,)
    is_selected = torch.zeros(n, dtype=torch.bool, device=device)
    sum_to_sel = torch.zeros(n, device=device, dtype=feats.dtype)   # 2·Σ_{s∈sel} K[s,·]
    sel = []
    for i in range(num_prototypes):
        s1 = colsum.clone()
        if not sel:
            s1 = s1 - 1.0                              # − K.diag().abs() (=1): constant
        else:
            s2 = (sum_to_sel + 1.0) / (len(sel) + 1)   # K.diag()=1
            s1 = s1 - s2
        s1[is_selected] = float('-inf')
        j = int(torch.argmax(s1).item())
        sel.append(j)
        is_selected[j] = True
        sum_to_sel += 2.0 * _rbf_rows(feats[j:j + 1], feats, gamma)[0]
    return sel


def mmd_herding_wo_plbl(feats, gamma, num_oracle, confident_mask, cratio):
    """Faithful port of the repo's select_prototypes_wo_plbl.

    Herd prototypes in MMD order over the combined already-chosen set; classify
    each picked candidate:
      - confident (in confident_mask) and pseudo-count < nplbl_ceil → PSEUDO
        (does NOT consume the oracle budget),
      - not confident → ORACLE (consumes budget),
      - confident but ceiling reached → mark pseudo, evict the oldest pseudo and
        promote it to ORACLE.
    Stops once `num_oracle` oracle prototypes are found.
    nplbl_ceil = int(cratio * num_oracle). Returns (oracle_local, pseudo_local)
    index lists in selection order. The greedy score is identical to mmd_herding,
    just accumulated over the any-selected (oracle ∪ pseudo) set.
    """
    n = feats.shape[0]
    num_oracle = min(num_oracle, n)
    device = feats.device
    nplbl_ceil = int(cratio * num_oracle)
    confident = torch.as_tensor(confident_mask, dtype=torch.bool, device=device)
    colsum = _colsum(feats, gamma)                       # (N,)
    is_any = torch.zeros(n, dtype=torch.bool, device=device)   # oracle ∪ pseudo
    sum_to_any = torch.zeros(n, device=device, dtype=feats.dtype)  # 2·Σ_{anysel} K[·]
    oracle, pseudo = [], []                              # local indices, selection order
    while len(oracle) < num_oracle and int(is_any.sum().item()) < n:
        s1 = colsum.clone()
        if not (oracle or pseudo):
            s1 = s1 - 1.0
        else:
            s1 = s1 - (sum_to_any + 1.0) / (len(oracle) + len(pseudo) + 1)
        s1[is_any] = float('-inf')
        j = int(torch.argmax(s1).item())
        is_any[j] = True
        sum_to_any += 2.0 * _rbf_rows(feats[j:j + 1], feats, gamma)[0]
        if bool(confident[j]) and len(pseudo) < nplbl_ceil:
            pseudo.append(j)
        elif not bool(confident[j]):
            oracle.append(j)
        else:                                            # confident but ceiling reached
            pseudo.append(j)
            oracle.append(pseudo.pop(0))                 # evict oldest pseudo → oracle
    return oracle, pseudo


class LamdaSampler(BaseSampler):
    name = 'lamda'
    display_name = 'LAMDA'

    def select(self, ctx, budget):
        # selection ablation: pure uncertainty (honors --class-balanced-query).
        # NOTE: label-distribution matching is a separate, cross-cutting training
        # mechanism (--ldm), handled in train.py — not here.
        if getattr(ctx.args, 'lamda_selection', 'herding') == 'entropy':
            entropy = ctx.pool_entropy(T=1.0)
            local = finalize_selection(ctx, entropy, budget)
            return ctx.to_global(local), None

        _, feats = ctx.pool_logits_features()          # raw bottleneck features (N, 512)
        feats = feats.to(ctx.device).to(torch.float32)
        D = feats.shape[1]
        g = getattr(ctx.args, 'lamda_gamma', 0.0)
        gamma = g if (g and g > 0) else 1.0 / D        # paper rule: 1/feature_dim

        # select_prototypes_wo_plbl: herd, sending confident prototypes (gap>Δ) to
        # the pseudo set (capped) and spending the oracle budget on the uncertain
        # ones. The pseudo set is stashed for the LDM estimate (train.py); it does
        # not affect what the model trains on.
        probs = ctx.pool_probs(T=1.0)                  # (N, C), cached
        top2 = probs.topk(2, dim=1).values
        confident_mask = (top2[:, 0] - top2[:, 1]) > getattr(ctx.args, 'ldm_delta', 0.8)
        cratio = 2 * (ctx.round_idx + 1)               # repo's plbl_cratio = 2*round
        oracle_local, pseudo_local = mmd_herding_wo_plbl(
            feats, gamma, budget, confident_mask, cratio)
        ctx.ldm_pseudo_indices = pseudo_local          # consumed by ldm.estimate (if --ldm on)
        return ctx.to_global(oracle_local), None
