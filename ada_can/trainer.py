"""
One epoch of CAN training (the CAL mechanism).

Ported verbatim from the monolith's train(). The computation, loss assembly,
backward calls, optimizer/scheduler/GRL stepping, and all prints are unchanged.
The only edits vs the monolith are cosmetic and RNG-free:
  - the `suorce` typo is renamed to `source_feats`;
  - the fully commented-out Ablation-1 block is removed.
This function is never modified by any sampler — ADA selection happens between
training phases on the frozen model, leaving the CAL training untouched.
"""
import time
import argparse

import torch
import numpy as np
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR

from utils.metric import accuracy
from utils.meter import AverageMeter, ProgressMeter
from utils.data import ForeverDataIterator

from ada_can.losses.pseudo_label import ConfidenceBasedSelfTrainingLoss
from ada_can.losses.supconloss import SupConLoss
from ada_can.losses.kl_div import KLDivergence

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(thresholding_module,
          source_train_iter: ForeverDataIterator,
          labeled_train_iter: ForeverDataIterator,
          unlabeled_train_iter: ForeverDataIterator,
          model, optimizer: SGD,
          lr_scheduler: LambdaLR,
          epoch: int,
          args: argparse.Namespace,
          global_epoch: int = None,
          baseline_mode: bool = False,
          has_target_labels=True):
    """
    Single epoch of CAN training.

    global_epoch: true training step counter across all phases and rounds.
                  Used to determine warmup_flag so supconloss is only disabled
                  for the first 5 epochs of Phase 1, not reset every round.
    """
    batch_time           = AverageMeter('Time', ':2.2f')
    data_time            = AverageMeter('Data', ':2.1f')
    cls_losses           = AverageMeter('Cls Loss', ':3.2f')
    self_training_losses = AverageMeter('Self Training Loss', ':3.2f')
    supconlosses         = AverageMeter('supconloss Loss', ':3.2f')
    losses               = AverageMeter('Loss', ':3.2f')
    cls_accs             = AverageMeter('Cls Acc', ':3.1f')
    pseudo_label_ratios  = AverageMeter('Pseudo Label Ratio', ':3.1f')
    pseudo_label_accs    = AverageMeter('Pseudo Label Acc', ':3.1f')
    _ps_true, _ps_pred = [], []      # threshold-passing (true, pseudo) pairs

    progress = ProgressMeter(
        args.iters_per_epoch,
        [batch_time, data_time, losses, cls_losses, self_training_losses,
         supconlosses, cls_accs, pseudo_label_accs, pseudo_label_ratios],
        prefix="Epoch: [{}]".format(epoch))

    self_training_criterion = ConfidenceBasedSelfTrainingLoss(
        args.threshold).to(device)
    kl_criterion     = KLDivergence(tau=2)
    supcon_criterion = SupConLoss(temperature=0.05).to(device)

    model.train()

    end        = time.time()
    batch_size = args.batch_size

    # Use global_epoch to determine warmup_flag so it only fires during the
    # true first warmup_epochs of Phase 1, not at the start of every round.
    effective_epoch = global_epoch if global_epoch is not None else epoch
    warmup_flag     = (effective_epoch < args.warmup_epochs)

    for i in range(args.iters_per_epoch):
        (x_s, x_s_strong), labels_s = next(source_train_iter)
        x_s        = x_s.to(device)
        x_s_strong = x_s_strong.to(device)
        labels_s   = labels_s.to(device)

        (x_l, x_l_strong), labels_l = next(labeled_train_iter)
        x_l        = x_l.to(device)
        x_l_strong = x_l_strong.to(device)
        labels_l   = labels_l.to(device)

        (x_u, x_u_strong), labels_u = next(unlabeled_train_iter)
        x_u        = x_u.to(device)
        x_u_strong = x_u_strong.to(device)
        labels_u   = labels_u.to(device)

        data_time.update(time.time() - end)
        optimizer.zero_grad()



        if has_target_labels:
            x = torch.cat((x_l, x_u), dim=0)
            outputs, midfeat, _, _ = model(x)
            y_l, y_u = outputs[:len(x_l)], outputs[len(x_l):]
        else:
            outputs, midfeat, _, _ = model(x_u)
            y_l = None
            y_u = outputs

        _, y_s_feat, _, y_s = model(x_s)

        source_ce_weak = F.cross_entropy(y_s, labels_s)

        if has_target_labels:
            target_ce_weak = F.cross_entropy(y_l, labels_l)
        else:
            target_ce_weak = torch.zeros((), device=device)

        cls_loss_weak = source_ce_weak + target_ce_weak
        cls_loss_weak.backward()

        # Cross entropy loss (strong augment)
        _, feat_s, _, y_s_strong = model(x_s_strong)

        source_ce_strong = F.cross_entropy(y_s_strong, labels_s)

        if has_target_labels:
            y_l_strong, _, _, _ = model(x_l_strong)
            target_ce_strong = F.cross_entropy(y_l_strong, labels_l)
        else:
            target_ce_strong = torch.zeros((), device=device)

        cls_loss_strong = args.trade_off_cls_strong * (
            target_ce_strong + source_ce_strong
        )

        # Self-training loss
        _, feat_u, y_u_strong, _ = model(x_u_strong)
        confidence, pseudo_labels = F.softmax(y_u.detach(), dim=1).max(dim=1)
        status            = thresholding_module.get_threshold(
            confidence, pseudo_labels, warmup_flag)
        dynamic_threshold = status['threshold']
        mask = (confidence > dynamic_threshold[pseudo_labels]).float()
        self_training_loss = (
            F.cross_entropy(y_u_strong, pseudo_labels, reduction='none') * mask
        ).mean()

        # SCA + CCA
        _, feat_s_c, _, y_s2 = model(x_s_strong, True)
        _, feat_u_c, y_u2, _ = model(x_u_strong, True)

        sampleloss_hard = (
            (F.cross_entropy(y_u2, pseudo_labels, reduction='none') * mask).mean() +
            F.cross_entropy(y_s2, labels_s))
        sampleloss_soft = (kl_criterion(y_s2, y_s_strong) +
                           kl_criterion(y_u2, y_u_strong))
        supconloss = (sampleloss_hard + sampleloss_soft) * 1.5

        feat_s_c, _  = feat_s_c
        feat_s, _    = feat_s
        _, feat_u_c  = feat_u_c
        _, feat_u    = feat_u

        source_feats   = torch.cat((feat_s_c, feat_s), 0)
        source_feats_y = torch.cat((labels_s, labels_s), 0)
        loss_s = supcon_criterion(
            source_feats.view([source_feats.shape[0], 1, -1]), source_feats_y).mean()

        target_unl = torch.cat((feat_u_c, feat_u), 0)
        target_unl_y = torch.cat((pseudo_labels, pseudo_labels), 0)

        # Original (without ablation 1)
        target = target_unl
        target_y = target_unl_y

        loss_t = supcon_criterion(
            target.view([target.shape[0], 1, -1]), target_y).mean()
        supconloss = (loss_t + loss_s) * 0.5 + supconloss

        if warmup_flag:
            (cls_loss_strong + self_training_loss).backward()
        else:
            (cls_loss_strong + supconloss + self_training_loss).backward()

        cls_loss = cls_loss_strong + cls_loss_weak
        cls_losses.update(cls_loss.item(), batch_size)
        loss = cls_loss + self_training_loss + supconloss
        losses.update(loss.item())
        supconlosses.update(supconloss.item())
        self_training_losses.update(self_training_loss.item())

        if has_target_labels:
            cls_acc = accuracy(y_l, labels_l)[0]
        else:
            cls_acc = accuracy(y_s, labels_s)[0]

        cls_accs.update(cls_acc.item(), batch_size)

        n_pseudo_labels = mask.sum()
        ratio = n_pseudo_labels / batch_size
        pseudo_label_ratios.update(ratio.item() * 100, batch_size)

        if n_pseudo_labels > 0:
            pseudo_labels_masked = pseudo_labels * mask - (1 - mask)
            n_correct = (pseudo_labels_masked == labels_u).float().sum()
            pseudo_label_acc = n_correct / n_pseudo_labels * 100
            pseudo_label_accs.update(pseudo_label_acc.item(), n_pseudo_labels)
            _m = mask.bool()
            _ps_true.append(labels_u[_m].detach().cpu())
            _ps_pred.append(pseudo_labels[_m].detach().cpu())

        optimizer.step()
        lr_scheduler.step()
        model.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

    # ── End of epoch pseudo label summary ─────────────────────────────────────
    print(f"\n  [Epoch {epoch} | Global {global_epoch} | "
          f"warmup={'ON' if warmup_flag else 'OFF'}]")
    print(f"  Pseudo label ratio:    {pseudo_label_ratios.avg:.2f}%")
    print(f"  Pseudo label accuracy: {pseudo_label_accs.avg:.2f}%")
    if _ps_true:
        from sklearn import metrics as _skm
        _t = torch.cat(_ps_true).numpy()
        _p = torch.cat(_ps_pred).numpy()
        _lbl = list(range(getattr(args, 'num_classes', 9)))
        _pf1 = _skm.f1_score(_t, _p, average='macro', labels=_lbl, zero_division=0) * 100
        _pf1p = _skm.f1_score(_t, _p, average=None, labels=_lbl, zero_division=0) * 100
        print(f"  Pseudo label macro-F1: {_pf1:.2f}%")
        print("  Pseudo label F1 per:  ", " ".join(f"{x:.1f}" for x in _pf1p))
    print(f"  Dynamic threshold:     "
          f"[{dynamic_threshold.min().item():.4f}, "
          f"{dynamic_threshold.max().item():.4f}] "
          f"mean={dynamic_threshold.mean().item():.4f}")
    print(f"  Cls loss:              {cls_losses.avg:.4f}")
    print(f"  Self-training loss:    {self_training_losses.avg:.4f}")
    print(f"  Supcon loss:           {supconlosses.avg:.4f}  "
          f"{'(disabled — warmup)' if warmup_flag else ''}")
    print(f"  Total loss:            {losses.avg:.4f}")
    print()

    return dynamic_threshold, loss.item()
