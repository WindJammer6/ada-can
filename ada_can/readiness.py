"""
Model-readiness diagnostics for CAN (gated by --log-readiness).

Signals returned per epoch (as a dict):
  A            weak/strong augmentation agreement on a fixed probe subset.
  Abal         A macro-averaged over weak-view predicted classes (minority churn visible).
  Pdrift       pseudo-label prototype drift between consecutive epochs.
  Pdrift_true  same, over the true-labeled init set (pure feature churn).
  D_heads      disagreement between the main head and a SHADOW head (own init/optimizer,
               trained a few CE steps per tick on detached features of a cached source
               subset + the init-labeled targets) — GDE-style boundary committee.
  PAD          proxy A-distance: held-out accuracy of a logistic source-vs-probe
               discriminator on current features, scaled to [0,2]; falls as CAN aligns.
  SND          soft neighborhood density (Saito et al., ICCV 2021) of probe softmax
               predictions — an unsupervised checkpoint-selection criterion.

All views are CACHED at init so curves reflect the model changing, not augmentation
noise. The shadow head uses a PRIVATE torch.Generator so the global RNG stream (and
therefore training trajectories) is untouched.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _forward(model, x, device, bs=64):
    """Batched (logits, emb) over a cached image tensor x, on cpu."""
    ls, es = [], []
    with torch.no_grad():
        for s in range(0, len(x), bs):
            logits, emb = model(x[s:s + bs].to(device), with_emb=True)
            ls.append(logits.cpu()); es.append(emb.cpu())
    return torch.cat(ls), torch.cat(es)


def _rankme(Z, eps=1e-7):
    """Effective rank of the feature matrix (Garrido et al., ICML 2023)."""
    s = torch.linalg.svdvals(Z.double())
    p = s / (s.sum() + eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))


def _nucnorm(P):
    """Nuclear norm of the softmax matrix, sqrt(N)-normalised (Deng et al., ICML 2023)."""
    return float(torch.linalg.svdvals(P.double()).sum() / (P.shape[0] ** 0.5))


def _infomax(P):
    """H(mean p) - mean H(p): prediction certainty plus predicted class diversity."""
    pb = P.mean(0)
    return float(-(pb * (pb + 1e-12).log()).sum()
                 + (P * (P + 1e-12).log()).sum(1).mean())


def _corrc(P):
    """Diagonal mass of the normalised class-correlation matrix P^T P."""
    M = (P.T @ P) / P.shape[0]
    return float(torch.diagonal(M).sum() / (M.sum() + 1e-12))


def _atc(src_logits, src_labels, tgt_logits):
    """Average Thresholded Confidence (Garg et al., ICLR 2022), neg-entropy score.
    Threshold is set on labelled SOURCE so the below-threshold rate matches the
    source error rate; the estimate is the fraction of TARGET above it."""
    ps = F.softmax(src_logits, 1); pt = F.softmax(tgt_logits, 1)
    ss = (ps * (ps + 1e-12).log()).sum(1)
    st = (pt * (pt + 1e-12).log()).sum(1)
    err = float((src_logits.argmax(1) != src_labels).float().mean())
    if not (0.0 < err < 1.0):
        return float((st > float(ss.min()) - 1.0).float().mean())
    tau = float(torch.quantile(ss, err))
    return float((st > tau).float().mean())


def _dev(src_emb, src_logits, src_labels, tgt_emb):
    """Deep Embedded Validation (You et al., ICML 2019) with the control variate.
    Density-ratio weights come from a deterministic logistic source-vs-target
    discriminator (lbfgs, no RNG)."""
    from sklearn.linear_model import LogisticRegression
    X = np.vstack([src_emb.numpy(), tgt_emb.numpy()])
    y = np.concatenate([np.zeros(len(src_emb)), np.ones(len(tgt_emb))])
    clf = LogisticRegression(max_iter=300, class_weight="balanced", random_state=0)
    clf.fit(X, y)
    p = clf.predict_proba(src_emb.numpy())[:, 1].clip(1e-4, 1 - 1e-4)
    w = (len(src_emb) / max(len(tgt_emb), 1)) * (p / (1 - p))
    L = F.cross_entropy(src_logits, src_labels, reduction="none").numpy()
    wL = w * L
    v = float(np.var(w))
    eta = -float(np.cov(wL, w)[0, 1]) / v if v > 1e-12 else 0.0
    return float(np.mean(wL) + eta * np.mean(w) - eta)


def _class_means(emb, labels, C):
    mu = torch.zeros(C, emb.shape[1])
    present = torch.zeros(C, dtype=torch.bool)
    for c in range(C):
        m = labels == c
        if m.any():
            mu[c] = emb[m].mean(0); present[c] = True
    return mu, present


def _rel_drift(mu_t, present_t, prev):
    if prev is None:
        return float("nan")
    mu_p, present_p = prev
    both = present_t & present_p
    if not both.any():
        return float("nan")
    num = (mu_t[both] - mu_p[both]).norm(dim=1)
    den = mu_t[both].norm(dim=1).clamp_min(1e-8)
    return float((num / den).mean())


def _snd(logits, T=0.05):
    """Soft neighborhood density on softmax predictions (higher = denser,
    more consistent neighborhoods). Diagonal excluded."""
    p = F.softmax(logits, dim=1)
    sim = p @ p.t()                                   # (N,N)
    sim.fill_diagonal_(float("-inf"))
    q = F.softmax(sim / T, dim=1)
    ent = -(q * (q + 1e-12).log()).sum(1)
    return float(ent.mean())


class ReadinessProbe:
    def __init__(self, aug_dataset, plain_dataset, init_plain_dataset,
                 pool_size, num_classes, device, eval_size=2000, seed=0,
                 source_eval_dataset=None, emb_dim=None, src_size=512,
                 pool_labels=None, purity_per_class=150, purity_ks=(5, 10, 20)):
        self.device = device
        self.C = num_classes
        self.emb_dim = emb_dim
        rng = np.random.default_rng(seed)
        n = min(eval_size, pool_size)
        idx = rng.choice(pool_size, size=n, replace=False)
        # cache weak/strong (fixed draw) + plain views of the subset
        xw, xs, xp = [], [], []
        for i in idx:
            (a, b), _ = aug_dataset[int(i)]      # MultipleApply -> [weak, strong]
            xw.append(a); xs.append(b)
            xp.append(plain_dataset[int(i)][0])
        self.x_weak = torch.stack(xw)
        self.x_strong = torch.stack(xs)
        self.x_plain = torch.stack(xp)
        # true-labeled init set (the 9), for pure-feature-drift signal
        xi, yi = [], []
        for j in range(len(init_plain_dataset)):
            x, y = init_plain_dataset[j]
            xi.append(x); yi.append(int(y))
        self.x_init = torch.stack(xi) if xi else None
        self.y_init = torch.tensor(yi) if yi else None
        # cached source subset (labels for shadow-head CE; feats re-extracted per tick)
        self.x_src = self.y_src = None
        if source_eval_dataset is not None and len(source_eval_dataset) > 0:
            m = min(src_size, len(source_eval_dataset))
            sidx = rng.choice(len(source_eval_dataset), size=m, replace=False)
            xs_, ys_ = [], []
            for i in sidx:
                x, y = source_eval_dataset[int(i)]
                xs_.append(x); ys_.append(int(y))
            self.x_src = torch.stack(xs_)
            self.y_src = torch.tensor(ys_)
        # shadow head: private RNG so the global stream (training) is untouched
        self._gen = torch.Generator().manual_seed(seed * 7919 + 13)
        self._shadow = None
        self._shadow_opt = None
        # ── class-stratified subset for macro k-NN purity ──────────────────
        # A uniform probe cannot support this metric on WM-811K: class 7 holds
        # 149/172950 samples, so a 2000-sample uniform draw yields ~2 of them and
        # per-class purity would be capped at (n_c-1)/k regardless of feature
        # quality. Sampling min(purity_per_class, n_c) per class removes the cap
        # and makes chance level a clean 1/C for every class.
        self.purity_ks = tuple(sorted(set(purity_ks)))
        self.x_pur = self.y_pur = None
        if pool_labels is not None:
            lab = np.asarray(pool_labels)
            pick = []
            for c in range(num_classes):
                c_idx = np.where(lab == c)[0]
                if len(c_idx) == 0:
                    continue
                take = min(purity_per_class, len(c_idx))
                pick.extend(rng.choice(c_idx, size=take, replace=False).tolist())
            if pick:
                xs, ys = [], []
                for i in pick:
                    xs.append(plain_dataset[int(i)][0])
                    ys.append(int(lab[i]))
                self.x_pur = torch.stack(xs)
                self.y_pur = torch.tensor(ys)
                cnt = np.bincount(np.asarray(ys), minlength=num_classes)
                kmax = self.purity_ks[-1]
                smallest = cnt[cnt > 0].min()
                if smallest <= kmax:
                    print(f"  [READINESS] WARNING: smallest purity class has "
                          f"{smallest} samples <= k={kmax}; that class's purity "
                          f"is capped at {(smallest-1)/kmax:.2f}", flush=True)
                print(f"  [READINESS] purity subset: {len(ys)} samples, "
                      f"per-class {cnt.tolist()}, k={self.purity_ks}", flush=True)

        self._prev = None        # (mu, present) pseudo-label
        self._prev_true = None   # (mu, present) true-label

    def _init_shadow(self, dim):
        self._shadow = nn.Linear(dim, self.C)
        with torch.no_grad():
            self._shadow.weight.normal_(0, 0.01, generator=self._gen)
            self._shadow.bias.zero_()
        self._shadow = self._shadow.to(self.device)
        self._shadow_opt = torch.optim.Adam(self._shadow.parameters(), lr=1e-3)

    @torch.no_grad()
    def compute(self, model):
        model.eval()
        out = {}
        # A / Abal: weak vs strong argmax agreement
        lw, _ = _forward(model, self.x_weak, self.device)
        ls, _ = _forward(model, self.x_strong, self.device)
        agree = (lw.argmax(1) == ls.argmax(1)).float()
        out["A"] = float(agree.mean())
        predw = lw.argmax(1)
        per = [agree[predw == c].mean() for c in range(self.C) if (predw == c).any()]
        out["Abal"] = float(torch.stack(per).mean()) if per else float("nan")
        # P: pseudo-label prototype drift (plain views)
        lp, ep = _forward(model, self.x_plain, self.device)
        _Pt = F.softmax(lp, 1)
        for _k, _fn in (("RankMe", lambda: _rankme(ep)),
                        ("NucNorm", lambda: _nucnorm(_Pt)),
                        ("InfoMax", lambda: _infomax(_Pt)),
                        ("CorrC", lambda: _corrc(_Pt))):
            try:
                out[_k] = _fn()
            except Exception:
                out[_k] = float("nan")
        mu, present = _class_means(ep, lp.argmax(1), self.C)
        out["Pdrift"] = _rel_drift(mu, present, self._prev)
        self._prev = (mu, present)
        # P_true + init features (reused for shadow training)
        out["Pdrift_true"] = float("nan")
        ei = None
        if self.x_init is not None:
            _, ei = _forward(model, self.x_init, self.device)
            mut, presentt = _class_means(ei, self.y_init, self.C)
            out["Pdrift_true"] = _rel_drift(mut, presentt, self._prev_true)
            self._prev_true = (mut, presentt)
        # SND: unsupervised checkpoint criterion on probe softmax
        out["SND"] = _snd(lp)
        # macro k-NN purity on the class-stratified subset. ORACLE diagnostic:
        # uses true target labels and is never exposed to the readiness controller.
        for _k in self.purity_ks:
            out["purity_k%d" % _k] = float("nan")
        if self.x_pur is not None:
            _, epur = _forward(model, self.x_pur, self.device)
            z = F.normalize(epur, dim=1)
            sim = z @ z.t()
            sim.fill_diagonal_(float("-inf"))            # exclude self
            kmax = min(self.purity_ks[-1], z.shape[0] - 1)
            nb = sim.topk(kmax, dim=1).indices           # (N, kmax)
            same = (self.y_pur[nb] == self.y_pur.unsqueeze(1)).float()
            for _k in self.purity_ks:
                kk = min(_k, kmax)
                per_sample = same[:, :kk].mean(1)
                vals = [per_sample[self.y_pur == c].mean()
                        for c in range(self.C) if (self.y_pur == c).any()]
                out["purity_k%d" % _k] = (float(torch.stack(vals).mean()) * 100
                                          if vals else float("nan"))
        # PAD + shadow head need source features
        out.setdefault("ATC", float("nan"))
        out.setdefault("DEV", float("nan"))
        out["PAD"] = float("nan")
        out["D_heads"] = float("nan")
        if self.x_src is not None:
            _lsrc, es = _forward(model, self.x_src, self.device)
            out["ATC"] = float("nan"); out["DEV"] = float("nan")
            try:
                out["ATC"] = _atc(_lsrc, self.y_src, lp)
            except Exception:
                pass
            try:
                out["DEV"] = _dev(es, _lsrc, self.y_src, ep)
            except Exception:
                pass
            # PAD: deterministic logistic source-vs-probe discriminator
            try:
                from sklearn.linear_model import LogisticRegression
                X = np.vstack([es.numpy(), ep.numpy()])
                y = np.concatenate([np.zeros(len(es)), np.ones(len(ep))])
                prm = np.random.default_rng(0).permutation(len(X))
                cut = int(0.8 * len(X))
                tr, te = prm[:cut], prm[cut:]
                clf = LogisticRegression(max_iter=200, class_weight="balanced")
                clf.fit(X[tr], y[tr])
                acc = float(clf.score(X[te], y[te]))
                out["PAD"] = max(0.0, min(2.0, 2.0 * (2.0 * acc - 1.0)))
            except Exception:
                pass
            # shadow head: few CE steps on detached feats, then disagreement
            dim = es.shape[1]
            if self._shadow is None:
                self._init_shadow(self.emb_dim or dim)
            xs_f = es.to(self.device)
            ys_l = self.y_src.to(self.device)
            if ei is not None:
                xs_f = torch.cat([xs_f, ei.to(self.device)])
                ys_l = torch.cat([ys_l, self.y_init.to(self.device)])
            with torch.enable_grad():
                self._shadow.train()
                for _ in range(5):
                    self._shadow_opt.zero_grad()
                    loss = F.cross_entropy(self._shadow(xs_f), ys_l)
                    loss.backward()
                    self._shadow_opt.step()
            self._shadow.eval()
            pred_shadow = self._shadow(ep.to(self.device)).argmax(1).cpu()
            out["D_heads"] = float((pred_shadow != lp.argmax(1)).float().mean())
        return out
