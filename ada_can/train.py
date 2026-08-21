"""
CAN + pluggable ADA selection: multi-round active domain adaptation.

Flow:
  Phase 1 — Warm-up:  source + unlabeled target (no labels), warmup_epochs
  Phase 2 — Active DA loop (num_rounds rounds):
      Each round:
        a) the chosen sampler selects per_round_budget new samples
        b) fine-tune current model for adapt_epochs on cumulative labeled set
        c) evaluate
  Phase 3 — Final training / evaluation

Key design decisions (unchanged from the monolith):
  - Optimizer, lr_scheduler, thresholding_module created ONCE before Phase 1 and
    never reset between rounds or phases. CAN's warmup_flag, dynamic thresholding,
    and exponential LR decay all require continuous global state.
  - global_epoch tracks true training progress across all phases so warmup_flag
    fires only during the first warmup_epochs of Phase 1.
  - thresholding_module.n_unlabeled_samples updated after each selection to
    reflect the shrinking pool, without discarding accumulated statistics.

The ONLY structural change vs the monolith is the active-selection step: the
inline if/elif over sampling strategies is replaced by a registry dispatch
(get_sampler + SamplerContext). For clue/random the registry calls the verbatim
legacy selection functions argument-for-argument, so results are bit-identical.

Run from the ADACAN-main/ directory:
    python -m ada_can.train -d wm -a resnet34 --epochs 100 -i 100 --seed 1 \
        --budget 27 --num-rounds 3 --adapt-epochs 20 --warmup-epochs 5 \
        --num-samples-per-class 0 --sampling-strategy clue
"""
import os
import random
import warnings
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from vision.transforms import MultipleApply
from utils.data import ForeverDataIterator
from utils.logger import CompleteLogger

from ada_can import data as data_mod
from ada_can import ldm
from ada_can.data import get_dataset_clue, build_loaders_for_round
from ada_can.models import get_model, ImageClassifier, DynamicThresholdingModule
from ada_can.evaluate import validate
from ada_can.visualise import visualise_sampling_round
from ada_can.trainer import train
from ada_can.samplers import get_sampler
from ada_can.samplers.base import SamplerContext


from ada_can.config import build_parser, CLASS_NAMES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


def main(args):

    run_stamp = datetime.now().strftime("%Y-%m-%d-%H_%M_%S")
    run_dir   = os.path.join(args.log_root, f"train-{run_stamp}")
    os.makedirs(run_dir, exist_ok=True)

    logger = CompleteLogger(run_dir, args.phase)
    print(args)

    # ── Reproducibility ───────────────────────────────────────────────────────
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')
    else:
        cudnn.benchmark = True

    # ── Epoch budget accounting ───────────────────────────────────────────────
    # Branch mode (Exp 2) does its own single acquisition and its own fixed
    # post-branch schedule, so the round/epoch consistency rules below do not
    # apply: --budget carries the branch acquisition size with --rounds 0.
    if args.resume_from:
        per_round_budget  = args.budget
        epochs_for_rounds = 0
        remaining_epochs  = 0
    elif args.num_rounds == 0:
        assert args.budget == 0, \
            "budget must be 0 when num_rounds is 0"
        per_round_budget  = 0
        epochs_for_rounds = 0
    else:
        assert args.budget % args.num_rounds == 0, \
            "budget must be divisible by num_rounds"
        per_round_budget  = args.budget // args.num_rounds
        epochs_for_rounds = args.num_rounds * args.adapt_epochs

    if not args.resume_from:
        remaining_epochs = args.epochs - args.warmup_epochs - epochs_for_rounds
    assert args.resume_from or remaining_epochs >= 0, (
        f"Not enough epochs: {args.epochs} total < "
        f"{args.warmup_epochs} warmup + {epochs_for_rounds} adapt "
        f"({args.num_rounds} rounds x {args.adapt_epochs} each). "
        f"Increase --epochs or reduce --adapt-epochs / --warmup-epochs.")

    # ── Transforms ───────────────────────────────────────────────────────────
    weak_augment   = data_mod.get_train_transform2(
        args.train_resizing, random_horizontal_flip=True)
    strong_augment = data_mod.get_train_transform2(
        args.train_resizing, random_horizontal_flip=True,
        auto_augment=args.auto_augment)
    labeled_train_transform   = MultipleApply([weak_augment, strong_augment])
    unlabeled_train_transform = MultipleApply([weak_augment, strong_augment])
    val_transform             = data_mod.get_val_transform2(args.val_resizing)

    print('\nlabeled_train_transform:  ', labeled_train_transform)
    print('unlabeled_train_transform:', unlabeled_train_transform)
    print('val_transform:            ', val_transform)

    # ── Dataset loading ───────────────────────────────────────────────────────
    split_seed = (
        args.seed
        if args.split_seed is None
        else args.split_seed
    )

    (source_dataset,
     target_dataset_labeled_init,
     target_dataset_val,
     target_dataset_unl_aug,
     target_dataset_unl_plain,
     target_dataset_test,
     source_save, target_save,
     target_unl_data,
     target_unl_labels,
     target_dataset_labeled_init_plain
     ) = get_dataset_clue(
        args.data,
        args.num_samples_per_class,
        labeled_train_transform,
        val_transform,
        unlabeled_train_transform=unlabeled_train_transform,
        seed=split_seed,
        data_root=args.data_root,
        direction=args.direction)

    num_classes          = target_dataset_labeled_init.num_classes
    args.num_classes     = num_classes
    args.warmup_unl_size = len(target_dataset_unl_aug)

    # Label-distribution matching (LDM): cross-cutting source re-weighting.
    # auto = on for lamda, off otherwise; on/off force it for any sampler.
    ldm_active = (args.ldm == 'on') or (args.ldm == 'auto' and args.sampling_strategy == 'lamda')
    source_labels = source_dataset.local_classes
    init_labels   = target_dataset_labeled_init.local_classes
    ldm_source_sampler = None
    if ldm_active:
        print(f"[LDM] active (--ldm={args.ldm}, strategy={args.sampling_strategy}, "
              f"delta={args.ldm_delta}) — source loader will follow the estimated "
              f"target label distribution after each selection round.")


    # ── Dataset summary ───────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    print(f"  Number of classes:              {num_classes}")
    print(f"  Source samples:                 {len(source_dataset)}")
    print(f"  Target — initial labeled:       {len(target_dataset_labeled_init)} "
          f"({args.num_samples_per_class} per class x {num_classes} classes)")
    print(f"  Target — val:                   {len(target_dataset_val)}")
    print(f"  Target — unlabeled pool:        {len(target_dataset_unl_aug)}")
    print(f"  Target — test:                  {len(target_dataset_test)}")
    print(f"  Total target samples:           "
          f"{len(target_dataset_labeled_init) + len(target_dataset_val) + len(target_dataset_unl_aug)}")
    print()
    print(f"  Acquisition budget:             {args.budget} total "
          f"({args.num_rounds} rounds x {per_round_budget} per round)")
    print(f"  Max total labeled (end):        "
          f"{len(target_dataset_labeled_init) + args.budget} "
          f"({len(target_dataset_labeled_init)} initial + {args.budget} acquired)")
    print("="*60)

    print(f"\nEpoch budget:  {args.epochs} total")
    print(f"  Warm-up:     {args.warmup_epochs} epochs  "
          f"({len(target_dataset_labeled_init)} initial labeled samples)")
    if args.num_rounds > 0:
        print(f"  Acquisition rounds: {args.num_rounds} x {args.adapt_epochs} = "
              f"{epochs_for_rounds} epochs")
        print(f"  Acquisition budget: {args.num_rounds} rounds x "
              f"{per_round_budget} samples/round = {args.budget} total")
    else:
        print(f"  CLUE rounds: none")
    print(f"  Remaining:   {remaining_epochs} epochs")

    # Tracks which indices into target_dataset_unl_aug have been selected.
    cumulative_labeled_indices = []

    # ── Model ──────────────────────────────────────────────────────────────────
    backbone   = get_model(
        args.arch, pretrained_checkpoint=args.pretrained_backbone,
        pretrained=False)
    pool_layer = nn.Identity() if args.no_pool else None
    model      = ImageClassifier(
        backbone, num_classes,
        bottleneck_dim=args.bottleneck_dim, width=args.width,
        pool_layer=pool_layer, finetune=args.finetune).to(device)

    # ── Optimizer, scheduler, thresholding — created ONCE, never reset ────────
    global_epoch        = 0
    thresholding_module = DynamicThresholdingModule(
        0.7, num_classes, len(target_dataset_unl_aug), device=device)
    optimizer           = SGD(model.get_parameters(), args.lr,
                              momentum=0.9, weight_decay=args.wd, nesterov=True)
    lr_scheduler        = LambdaLR(
        optimizer,
        lambda x: args.lr * (1. + args.lr_gamma * float(x)) ** (-args.lr_decay))


    # ────────────────────────────────────────────────────────────────────────
    # Baseline CAN algorithm (no active selection)
    # ────────────────────────────────────────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════
    # Exp-2 BRANCH MODE: resume a saved checkpoint, make ONE acquisition with
    # the named strategy, train a fixed post-branch budget, report. Every
    # strategy branching from a given checkpoint sees an identical model state,
    # labelled set and unlabelled pool.
    # ══════════════════════════════════════════════════════════════════════
    if args.resume_from:
        ck = torch.load(args.resume_from, map_location=device, weights_only=False)
        assert ck['direction'] == args.direction, \
            f"checkpoint direction {ck['direction']} != {args.direction}"
        assert ck['split_seed'] == split_seed, \
            f"checkpoint split_seed {ck['split_seed']} != {split_seed}"
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        lr_scheduler.load_state_dict(ck['lr_scheduler'])
        for _k, _v in (ck.get('thresholding') or {}).items():
            if _v is not None and hasattr(thresholding_module, _k):
                setattr(thresholding_module, _k, _v)
        _rs = ck['rng']['torch']
        torch.set_rng_state(_rs.cpu() if hasattr(_rs, 'cpu') else _rs)
        np.random.set_state(ck['rng']['numpy'])
        random.setstate(ck['rng']['random'])
        cumulative_labeled_indices = list(ck['cumulative_labeled_indices'])
        global_epoch = ck['completed_epochs']
        print(f"\n[BRANCH] resumed {args.resume_from} at epoch {global_epoch} | "
              f"strategy={args.branch_strategy} | "
              f"post_branch_epochs={args.post_branch_epochs}", flush=True)

        # ── one acquisition ────────────────────────────────────────────────
        model.eval()
        _excl = list(cumulative_labeled_indices)
        if args.select_pool_cap:
            _all = np.arange(len(target_dataset_unl_plain))
            _av = (np.setdiff1d(_all, np.array(_excl, dtype=int))
                   if _excl else _all)
            if len(_av) > args.select_pool_cap:
                _keep = np.random.default_rng(split_seed).choice(
                    _av, size=args.select_pool_cap, replace=False)
                _excl = _excl + np.setdiff1d(_av, _keep).tolist()
                print(f"[BRANCH] selection pool capped to {args.select_pool_cap} "
                      f"of {len(_av)} candidates", flush=True)
        ctx = SamplerContext(
            model=model, pool_plain=target_dataset_unl_plain,
            already_labeled_indices=_excl,
            true_labeled_indices=cumulative_labeled_indices,
            num_classes=num_classes,
            args=args, device=device, round_idx=0, seed_base=split_seed,
            labeled_init_plain=target_dataset_labeled_init_plain,
            source_eval_dataset=source_save,
            target_unl_labels=target_unl_labels,
            thresholding_module=thresholding_module,
            pool_aug=target_dataset_unl_aug)
        _budget = args.budget if args.budget else 9
        new_indices, _ = get_sampler(args.branch_strategy).select(ctx, _budget)
        print(f"[ADACAN] round 0 selected: {sorted(new_indices)}", flush=True)
        cumulative_labeled_indices.extend(new_indices)
        _pk = target_unl_labels[np.array(new_indices)]
        _u, _c = np.unique(_pk, return_counts=True)
        print(f"  Cumulative selected dist:  {dict(zip(_u.tolist(), _c.tolist()))}",
              flush=True)
        thresholding_module.n_unlabeled_samples = (
            len(target_dataset_unl_aug) - len(cumulative_labeled_indices))

        # ── post-branch training ───────────────────────────────────────────
        (source_train_loader, labeled_train_loader, unlabeled_train_loader,
         val_loader, test_loader, has_target_labels) = build_loaders_for_round(
            source_dataset, target_dataset_labeled_init, target_dataset_unl_aug,
            target_dataset_val, target_dataset_test,
            cumulative_labeled_indices, args)
        source_train_iter    = ForeverDataIterator(source_train_loader)
        labeled_train_iter   = ForeverDataIterator(labeled_train_loader)
        unlabeled_train_iter = ForeverDataIterator(unlabeled_train_loader)

        best_acc1, best_acc_test, best_dict = 0.0, 0.0, None
        for _e in range(args.post_branch_epochs):
            dynamic_threshold, _ = train(
                thresholding_module, source_train_iter, labeled_train_iter,
                unlabeled_train_iter, model, optimizer, lr_scheduler, _e, args,
                global_epoch=global_epoch, baseline_mode=False,
                has_target_labels=has_target_labels)
            global_epoch += 1
            acc1 = (validate(val_loader, model, args, device, num_classes)[0]
                    if len(target_dataset_val) > 0 else 0.0)
            acct, _, Dt, _ = validate(test_loader, model, args, device,
                                      num_classes,
                                      threshold=dynamic_threshold.cpu())
            if acc1 >= best_acc1 or abs(acc1 - best_acc1) < 0.001:
                best_acc_test, best_dict = acct, Dt
            best_acc1 = max(acc1, best_acc1)
            print(f"[Branch Epoch {_e+1}/{args.post_branch_epochs}] "
                  f"Val: {acc1:.2f} | Test: {acct:.2f} | "
                  f"TestF1: {Dt['f1']:.2f} | Global Epoch: {global_epoch}",
                  flush=True)

        print("\n" + "=" * 60)
        print("FINAL RESULTS (branch)")
        print("=" * 60)
        print("best_acc_val = {:3.1f}".format(best_acc1))
        print(f"best acc test (Phase 3): {best_acc_test:.4f}")
        if best_dict:
            print(f"best acc per class:      {best_dict['acc_per']}")
            print(f"best f1:                 {best_dict['f1']:.4f}")
            print('best f1 per: ', *best_dict['f1_per'])
            print(f"best recall:             {best_dict['recall']:.4f}")
            print(f"best precision:          {best_dict['precision']:.4f}")
        logger.close()
        return

    baseline_mode = (args.num_rounds == 0) and (args.budget == 0)

    if baseline_mode:
        print("\n[Baseline mode] Running exact original CAN training loop")

        source_train_loader = DataLoader(
            source_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            drop_last=True
        )

        labeled_train_loader = DataLoader(
            target_dataset_labeled_init,
            batch_size=min(args.batch_size, len(target_dataset_labeled_init)),
            shuffle=True,
            num_workers=args.workers,
            drop_last=True
        )

        unlabeled_train_loader = DataLoader(
            target_dataset_unl_aug,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            drop_last=True
        )

        source_train_iter = ForeverDataIterator(source_train_loader)
        labeled_train_iter = ForeverDataIterator(labeled_train_loader)
        unlabeled_train_iter = ForeverDataIterator(unlabeled_train_loader)

        val_loader = DataLoader(
            target_dataset_val,
            batch_size=min(args.batch_size, len(target_dataset_val)),
            shuffle=False,
            num_workers=args.workers
        )

        test_loader = DataLoader(
            target_dataset_test,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers
        )

        best_acc1 = 0.0
        best_acc_test = 0.0
        best_dict = None

        has_target_labels = len(target_dataset_labeled_init) > 0

        if not has_target_labels:
            raise ValueError(
                "Baseline CAN requires target labels. "
                "Use --num-samples-per-class > 0, or use selection mode with --budget > 0."
            )

        _ckpt_at = {int(x) for x in
                    (args.save_checkpoints_at or '').replace(' ', '').split(',') if x}
        if _ckpt_at:
            assert getattr(args, 'log_readiness', 'off') == 'on', \
                "--save-checkpoints-at requires --log-readiness on"
            print(f"[CKPT] will save at completed epochs {sorted(_ckpt_at)}", flush=True)
        _probe = None
        _last_A = None
        _last_Dt = None
        _best_snd = -1.0
        _best_dict_snd = None
        _best_f1_oracle = -1.0
        if getattr(args, 'log_readiness', 'off') == 'on':
            from ada_can.readiness import ReadinessProbe
            _probe = ReadinessProbe(
                target_dataset_unl_aug, target_dataset_unl_plain,
                target_dataset_labeled_init_plain,
                len(target_dataset_unl_plain), num_classes, device,
                eval_size=args.readiness_eval_size, seed=split_seed,
                source_eval_dataset=source_save, emb_dim=args.bottleneck_dim,
                pool_labels=target_unl_labels,
                purity_per_class=args.purity_per_class,
                purity_ks=(5, 10, args.purity_k))

        for epoch in range(args.epochs):
            dynamic_threshold, loss = train(
                thresholding_module,
                source_train_iter,
                labeled_train_iter,
                unlabeled_train_iter,
                model,
                optimizer,
                lr_scheduler,
                epoch,
                args,
                global_epoch=epoch,
                baseline_mode=True,
                has_target_labels=has_target_labels
            )

            acc1, avg, D, _ = validate(
                val_loader, model, args, device, num_classes
            )
            acct, avgt, Dt, pseudo = validate(
                test_loader, model, args, device, num_classes,
                threshold=dynamic_threshold.cpu()
            )
            _last_Dt = Dt

            if _probe is not None:
                _pr = _probe.compute(model); _A, _Pd, _Pdt, _Abal = _pr["A"], _pr["Pdrift"], _pr["Pdrift_true"], _pr["Abal"]; _best_f1_oracle = (_last_Dt["f1"] if _last_Dt and _last_Dt["f1"] > _best_f1_oracle else _best_f1_oracle); (_best_snd, _best_dict_snd) = ((_pr["SND"], _last_Dt) if (_last_Dt and _pr["SND"] > _best_snd) else (_best_snd, _best_dict_snd))
                _last_A = (_A, _Abal)
                print(f"[READINESS] g{epoch} dir={args.direction} A={_A:.4f} Abal={_Abal:.4f} "
                      f"Pdrift={_Pd:.4f} Pdrift_true={_Pdt:.4f} " f"TestF1={(_last_Dt['f1'] if _last_Dt else float('nan')):.2f} "
                      f"RankMe={_pr.get('RankMe', float('nan')):.2f} "
                      f"NucNorm={_pr.get('NucNorm', float('nan')):.4f} "
                      f"InfoMax={_pr.get('InfoMax', float('nan')):.4f} "
                      f"CorrC={_pr.get('CorrC', float('nan')):.4f} "
                      f"ATC={_pr.get('ATC', float('nan')):.4f} "
                      f"DEV={_pr.get('DEV', float('nan')):.4f} "
                      f"D={_pr['D_heads']:.4f} PAD={_pr['PAD']:.4f} SND={_pr['SND']:.4f} "
                      f"Pur{args.purity_k}={_pr.get('purity_k%d' % args.purity_k, float('nan')):.2f} "
                      f"Pur5={_pr.get('purity_k5', float('nan')):.2f} "
                      f"Pur10={_pr.get('purity_k10', float('nan')):.2f}", flush=True)

            # ── Exp-2 prefix: save a resumable branch point ────────────────
            if _ckpt_at and (epoch + 1) in _ckpt_at:
                _ck_dir = os.path.join(args.log_root, "checkpoints")
                os.makedirs(_ck_dir, exist_ok=True)
                _ck_path = os.path.join(_ck_dir, f"ckpt_ep{epoch + 1:03d}.pth")
                torch.save({
                    'completed_epochs':  epoch + 1,
                    'readiness_g_index': epoch,      # matches "[READINESS] g{epoch}"
                    'model':             model.state_dict(),
                    'optimizer':         optimizer.state_dict(),
                    'lr_scheduler':      lr_scheduler.state_dict(),
                    'thresholding': {k: getattr(thresholding_module, k)
                                     for k in ('p_model', 'label_hist', 'time_p')
                                     if hasattr(thresholding_module, k)},
                    'cumulative_labeled_indices': list(cumulative_labeled_indices),
                    'direction':  args.direction,
                    'split_seed': split_seed,
                    'model_seed': args.seed,
                    'rng': {'torch': torch.get_rng_state(),
                            'numpy': np.random.get_state(),
                            'random': random.getstate()},
                }, _ck_path)
                print(f"[CKPT] saved {_ck_path} (after {epoch + 1} epochs)", flush=True)

            if acc1 >= best_acc1 or abs(acc1 - best_acc1) < 0.001:
                best_acc_test = acct
                best_dict = Dt

            best_acc1 = max(acc1, best_acc1)

        print("best_acc_val = {:3.1f}".format(best_acc1))
        print('best acc test %f' % (best_acc_test))
        print('best acc per: ', *best_dict['acc_per'])
        print('best f1: ', best_dict['f1'])
        print('best f1 per: ', *best_dict['f1_per'])
        print('best recall: ', best_dict['recall'])
        print('best precision: ', best_dict['precision'])

        logger.close()
        return

    # ────────────────────────────────────────────────────────────────────────
    # PHASE 1: Warm-up
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"PHASE 1: Warm-up ({args.warmup_epochs} epochs) — "
          f"{len(target_dataset_labeled_init)} initial labeled samples")
    print("="*60)

    warmup_has_target_labels = len(target_dataset_labeled_init) > 0
    print(f"[Phase 1] warmup_has_target_labels = {warmup_has_target_labels}")

    source_train_loader = DataLoader(
        source_dataset,
        batch_size=args.batch_size,
        shuffle=True, num_workers=args.workers, drop_last=True)
    # Labeled warmup loader — safe even if init set is empty
    if len(target_dataset_labeled_init) > 0:
        warmup_labeled_loader = DataLoader(
            target_dataset_labeled_init,
            batch_size=min(args.batch_size, len(target_dataset_labeled_init)),
            shuffle=True, num_workers=args.workers, drop_last=False)
    else:
        # No real target labels.
        # Dummy only prevents DataLoader/ForeverDataIterator crash.
        # train(..., has_target_labels=False) will ignore labels_l.
        dummy = Subset(target_dataset_unl_aug, [0, 1])
        warmup_labeled_loader = DataLoader(
            dummy, batch_size=2, shuffle=False, num_workers=0)

    unlabeled_train_loader = DataLoader(
        target_dataset_unl_aug,
        batch_size=args.batch_size,
        shuffle=True, num_workers=args.workers, drop_last=True)

    if len(target_dataset_val) > 0:
        val_loader = DataLoader(
            target_dataset_val,
            batch_size=min(args.batch_size, len(target_dataset_val)),
            shuffle=False, num_workers=args.workers)
    else:
        val_loader = None

    source_train_iter    = ForeverDataIterator(source_train_loader)
    labeled_train_iter   = ForeverDataIterator(warmup_labeled_loader)
    unlabeled_train_iter = ForeverDataIterator(unlabeled_train_loader)

    _probe = None
    _last_A = None
    _last_Dt = None
    _ema_val = None
    _best_snd = -1.0
    _best_dict_snd = None
    _best_f1_oracle = -1.0
    if getattr(args, 'log_readiness', 'off') == 'on':
        from ada_can.readiness import ReadinessProbe
        _probe = ReadinessProbe(
            target_dataset_unl_aug, target_dataset_unl_plain,
            target_dataset_labeled_init_plain,
            len(target_dataset_unl_plain), num_classes, device,
            eval_size=args.readiness_eval_size, seed=split_seed,
                source_eval_dataset=source_save, emb_dim=args.bottleneck_dim,
                pool_labels=target_unl_labels,
                purity_per_class=args.purity_per_class,
                purity_ks=(5, 10, args.purity_k))

    for epoch in range(args.warmup_epochs):
        dynamic_threshold, loss = train(
            thresholding_module,
            source_train_iter, labeled_train_iter, unlabeled_train_iter,
            model, optimizer, lr_scheduler, epoch, args,
            global_epoch=global_epoch, baseline_mode=baseline_mode,
            has_target_labels=warmup_has_target_labels)
        global_epoch += 1
        if len(target_dataset_val) > 0:
            acc1, _, _Dv, _ = validate(
                val_loader, model, args, device, num_classes)
            if _Dv:
                _mr = float(_Dv['recall'])
                _mr = _mr / 100.0 if _mr > 1.5 else _mr
                _ema_val = _mr if _ema_val is None else 0.7 * _ema_val + 0.3 * _mr
        else:
            acc1 = 0.0
        print(f"[Warmup Epoch {epoch+1}/{args.warmup_epochs}] "
              f"Val Acc: {acc1:.2f} | Global Epoch: {global_epoch}")
        if _probe is not None:
            _pr = _probe.compute(model); _A, _Pd, _Pdt, _Abal = _pr["A"], _pr["Pdrift"], _pr["Pdrift_true"], _pr["Abal"]; _best_f1_oracle = (_last_Dt["f1"] if _last_Dt and _last_Dt["f1"] > _best_f1_oracle else _best_f1_oracle); (_best_snd, _best_dict_snd) = ((_pr["SND"], _last_Dt) if (_last_Dt and _pr["SND"] > _best_snd) else (_best_snd, _best_dict_snd))
            _last_A = (_A, _Abal)
            print(f"[READINESS] g{global_epoch} dir={args.direction} A={_A:.4f} Abal={_Abal:.4f} "
                  f"Pdrift={_Pd:.4f} Pdrift_true={_Pdt:.4f} " f"TestF1={(_last_Dt['f1'] if _last_Dt else float('nan')):.2f} "
                      f"RankMe={_pr.get('RankMe', float('nan')):.2f} "
                      f"NucNorm={_pr.get('NucNorm', float('nan')):.4f} "
                      f"InfoMax={_pr.get('InfoMax', float('nan')):.4f} "
                      f"CorrC={_pr.get('CorrC', float('nan')):.4f} "
                      f"ATC={_pr.get('ATC', float('nan')):.4f} "
                      f"DEV={_pr.get('DEV', float('nan')):.4f} "
                      f"D={_pr['D_heads']:.4f} PAD={_pr['PAD']:.4f} SND={_pr['SND']:.4f} "
                      f"Pur{args.purity_k}={_pr.get('purity_k%d' % args.purity_k, float('nan')):.2f} "
                      f"Pur5={_pr.get('purity_k5', float('nan')):.2f} "
                      f"Pur10={_pr.get('purity_k10', float('nan')):.2f}", flush=True)

    # ────────────────────────────────────────────────────────────────────────
    # PHASE 2: Multi-round active DA loop (skipped if num_rounds == 0)
    # ────────────────────────────────────────────────────────────────────────
    round_results = []
    _wait_spent = 0

    if args.num_rounds > 0:
        print("\n" + "="*60)
        print(f"PHASE 2: Multi-round {args.sampling_strategy.upper()} Active DA")
        print("="*60)

        for round_idx in range(args.num_rounds):
            print(f"\n{'='*60}")
            print(f"ROUND {round_idx+1}/{args.num_rounds} — "
                  f"selecting {per_round_budget} new samples | "
                  f"adapt for {args.adapt_epochs} epochs")
            print("="*60)

            # ── Readiness-triggered wait: train until EMA(Abal) >= thr ───────
            if getattr(args, 'round_trigger', 'fixed') != 'fixed':
                assert _probe is not None, \
                    "--round-trigger abal requires --log-readiness on"
                _dl = [int(x) for x in args.trigger_deadlines.split(',')]
                _deadline = _dl[round_idx] if round_idx < len(_dl) else _dl[-1]
                _ema = _last_A[1] if _last_A is not None else None
                _waited = 0
                _wait_htl = (warmup_has_target_labels if round_idx == 0
                             else has_target_labels)
                while (_ema is None or _ema < args.trigger_thr) \
                        and global_epoch < _deadline:
                    dynamic_threshold, loss = train(
                        thresholding_module,
                        source_train_iter, labeled_train_iter, unlabeled_train_iter,
                        model, optimizer, lr_scheduler, _waited, args,
                        global_epoch=global_epoch, baseline_mode=baseline_mode,
                        has_target_labels=_wait_htl)
                    global_epoch += 1
                    _wait_spent += 1
                    _waited += 1
                    _pr = _probe.compute(model); _A, _Pd, _Pdt, _Abal = _pr["A"], _pr["Pdrift"], _pr["Pdrift_true"], _pr["Abal"]; _best_f1_oracle = (_last_Dt["f1"] if _last_Dt and _last_Dt["f1"] > _best_f1_oracle else _best_f1_oracle); (_best_snd, _best_dict_snd) = ((_pr["SND"], _last_Dt) if (_last_Dt and _pr["SND"] > _best_snd) else (_best_snd, _best_dict_snd))
                    _last_A = (_A, _Abal)
                    _b = args.trigger_ema_beta
                    _ema = _Abal if _ema is None else _b * _ema + (1 - _b) * _Abal
                    print(f"[WAIT] g{global_epoch} dir={args.direction} "
                          f"Abal={_Abal:.4f} ema={_ema:.4f} "
                          f"thr={args.trigger_thr}", flush=True)
                _ema_p = _ema if _ema is not None else float('nan')
                print(f"[TRIGGER] round {round_idx} fired at g{global_epoch} "
                      f"ema_abal={_ema_p:.4f} waited={_waited}", flush=True)

            # ── Step a: active sample selection via the sampler registry ──────
            model.eval()

            _sched = [s for s in (getattr(args, 'round_strategies', '') or '').split(',') if s]
            _strat = _sched[round_idx] if _sched and round_idx < len(_sched) else args.sampling_strategy
            if _sched:
                print(f"[ROUND-STRAT] round {round_idx} using strategy: {_strat}", flush=True)
            sampler = get_sampler(_strat)
            ctx = SamplerContext(
                model=model,
                pool_plain=target_dataset_unl_plain,
                already_labeled_indices=cumulative_labeled_indices,
                num_classes=num_classes,
                args=args,
                device=device,
                round_idx=round_idx,
                seed_base=split_seed,
                labeled_init_plain=target_dataset_labeled_init_plain,
                source_eval_dataset=source_save,
                target_unl_labels=target_unl_labels,
                thresholding_module=thresholding_module,
                readiness_state=_last_A,
                pool_aug=target_dataset_unl_aug,
                val_state=_ema_val,
            )
            new_indices, cluster_centers = sampler.select(ctx, per_round_budget)
            strategy_name = sampler.display_name

            # explicit, stable per-round record of the selected indices
            print(f"[ADACAN] round {round_idx} selected: {sorted(new_indices)}")

            cumulative_labeled_indices.extend(new_indices)
            # Label distribution of newly selected samples
            new_labels = target_unl_labels[np.array(new_indices)]
            unique, counts = np.unique(new_labels, return_counts=True)

            # Label distribution of all selected samples so far
            cum_labels = target_unl_labels[np.array(cumulative_labeled_indices)]
            unique_c, counts_c = np.unique(cum_labels, return_counts=True)

            # Update pool size on existing module — do NOT recreate it.
            # This preserves accumulated class-wise confidence statistics.
            thresholding_module.n_unlabeled_samples = (
                len(target_dataset_unl_aug) - len(cumulative_labeled_indices))

            total_labeled = (
                len(target_dataset_labeled_init) +
                len(cumulative_labeled_indices)
            )

            print(f"  Initial labels:        {len(target_dataset_labeled_init)}")
            print(f"  Cumulative selected:   {len(cumulative_labeled_indices)}")
            print(f"  Total labeled:         {total_labeled}")

            print(f"  New selected labels:   "
                f"{dict(zip(unique.tolist(), counts.tolist()))}")

            print(f"  Cumulative selected dist:  "
                f"{dict(zip(unique_c.tolist(), counts_c.tolist()))}")

            # ── Per-round selection visualisation ──────────────────────────
            # DO NOT DELETE. Beyond the plots, this call constructs a
            # DataLoader(num_workers=4); PyTorch seeds each DataLoader iterator
            # from the GLOBAL generator, so removing it shifts the RNG stream
            # and changes every subsequent batch order and acquisition. All
            # ADACAN-v2/v3 recorded results were produced with this call in
            # place, and dropping it makes them irreproducible (verified:
            # entropy/forward/split0 gives 92.99 without it, 89.94 with it).
            visualise_sampling_round(
                model=model,
                unlabeled_dataset_plain=target_dataset_unl_plain,
                raw_images=target_unl_data,
                true_labels=target_unl_labels,
                new_selected_indices=new_indices,
                previously_selected_indices=cumulative_labeled_indices[:-len(new_indices)],
                cluster_centers=cluster_centers,
                round_idx=round_idx,
                num_classes=num_classes,
                class_names=CLASS_NAMES,
                emb_dim=args.bottleneck_dim,
                batch_size=args.batch_size,
                softmax_temp=args.softmax_t,
                save_dir=os.path.join(run_dir, 'plots', args.sampling_strategy),
                strategy_name=strategy_name
            )


            # ── LDM: re-weight source to the estimated target label dist ──────
            if ldm_active:
                # repo's nplbl_ceil = 2 * round * per_round_budget (round is 1-based)
                max_pseudo = 2 * (round_idx + 1) * per_round_budget
                sampled_dist = ldm.estimate_target_label_dist(
                    ctx, init_labels, cumulative_labeled_indices,
                    target_unl_labels, delta=args.ldm_delta, max_pseudo=max_pseudo)
                ldm_source_sampler = ldm.build_source_sampler(
                    source_labels, sampled_dist, num_classes)
                print(f"  [LDM] estimated target dist: "
                      f"{np.round(sampled_dist, 4).tolist()}")

            # ── Step b: Build loaders ─────────────────────────────────────────
            (source_train_loader, labeled_train_loader,
             unlabeled_train_loader, val_loader,
             test_loader, has_target_labels) = build_loaders_for_round(
                source_dataset,
                target_dataset_labeled_init,
                target_dataset_unl_aug,
                target_dataset_val,
                target_dataset_test,
                cumulative_labeled_indices,
                args,
                source_sampler=ldm_source_sampler)

            source_train_iter    = ForeverDataIterator(source_train_loader)
            labeled_train_iter   = ForeverDataIterator(labeled_train_loader)
            unlabeled_train_iter = ForeverDataIterator(unlabeled_train_loader)


            # ── Step c: Fine-tune ─────────────────────────────────────────────
            best_acc1_round     = 0.0
            best_acc_test_round = 0.0
            best_dict_round     = None

            for epoch in range(args.adapt_epochs):
                dynamic_threshold, loss = train(
                    thresholding_module,
                    source_train_iter, labeled_train_iter, unlabeled_train_iter,
                    model, optimizer, lr_scheduler, epoch, args,
                    global_epoch=global_epoch, baseline_mode=baseline_mode,
                    has_target_labels=has_target_labels)
                global_epoch += 1
                if len(target_dataset_val) > 0:
                    acc1, _, D, _ = validate(
                        val_loader, model, args, device, num_classes)
                    if D:
                        _mr = float(D['recall'])
                        _mr = _mr / 100.0 if _mr > 1.5 else _mr
                        _ema_val = _mr if _ema_val is None else 0.7 * _ema_val + 0.3 * _mr
                else:
                    acc1 = 0.0
                acct, _, Dt, _ = validate(
                    test_loader, model, args, device, num_classes,
                    threshold=dynamic_threshold.cpu())
                _last_Dt = Dt
                if acc1 >= best_acc1_round or abs(acc1 - best_acc1_round) < 0.001:
                    best_acc_test_round = acct
                    best_dict_round = Dt
                best_acc1_round = max(acc1, best_acc1_round)
                print(f"[Round {round_idx+1} Epoch {epoch+1}/{args.adapt_epochs}] "
                      f"Val: {acc1:.2f} | Test: {acct:.2f} | "
                      f"TestF1: {Dt['f1']:.2f} | Global Epoch: {global_epoch}",
                      flush=True)
                if _probe is not None:
                    _pr = _probe.compute(model); _A, _Pd, _Pdt, _Abal = _pr["A"], _pr["Pdrift"], _pr["Pdrift_true"], _pr["Abal"]; _best_f1_oracle = (_last_Dt["f1"] if _last_Dt and _last_Dt["f1"] > _best_f1_oracle else _best_f1_oracle); (_best_snd, _best_dict_snd) = ((_pr["SND"], _last_Dt) if (_last_Dt and _pr["SND"] > _best_snd) else (_best_snd, _best_dict_snd))
                    _last_A = (_A, _Abal)
                    print(f"[READINESS] g{global_epoch} dir={args.direction} A={_A:.4f} Abal={_Abal:.4f} "
                          f"Pdrift={_Pd:.4f} Pdrift_true={_Pdt:.4f} " f"TestF1={(_last_Dt['f1'] if _last_Dt else float('nan')):.2f} "
                      f"RankMe={_pr.get('RankMe', float('nan')):.2f} "
                      f"NucNorm={_pr.get('NucNorm', float('nan')):.4f} "
                      f"InfoMax={_pr.get('InfoMax', float('nan')):.4f} "
                      f"CorrC={_pr.get('CorrC', float('nan')):.4f} "
                      f"ATC={_pr.get('ATC', float('nan')):.4f} "
                      f"DEV={_pr.get('DEV', float('nan')):.4f} "
                      f"D={_pr['D_heads']:.4f} PAD={_pr['PAD']:.4f} SND={_pr['SND']:.4f} "
                      f"Pur{args.purity_k}={_pr.get('purity_k%d' % args.purity_k, float('nan')):.2f} "
                      f"Pur5={_pr.get('purity_k5', float('nan')):.2f} "
                      f"Pur10={_pr.get('purity_k10', float('nan')):.2f}", flush=True)

            print(f"\n  [Round {round_idx+1} Result] "
                  f"Best Val Acc: {best_acc1_round:.2f} | "
                  f"Best Test Acc: {best_acc_test_round:.2f} | "
                  f"Global Epoch: {global_epoch}")
            round_results.append({
                'round':         round_idx + 1,
                'n_labeled':     total_labeled,
                'best_val_acc':  best_acc1_round,
                'best_test_acc': best_acc_test_round,
                'best_dict':     best_dict_round})

    else:
        print("\n[Skipping Phase 2 — num_rounds=0, no selection]")

    # ────────────────────────────────────────────────────────────────────────
    # PHASE 3: Remaining epochs with all labels
    # ────────────────────────────────────────────────────────────────────────
    total_labeled = (len(target_dataset_labeled_init) +
                     len(cumulative_labeled_indices))
    print("\n" + "="*60)
    remaining_epochs = max(0, remaining_epochs - _wait_spent)
    print(f"PHASE 3: Remaining training ({remaining_epochs} epochs) — "
          f"{total_labeled} total labeled samples "
          f"({len(target_dataset_labeled_init)} initial + "
          f"{len(cumulative_labeled_indices)} selected)")
    print("="*60)

    best_acc1     = 0.0
    best_acc_test = 0.0
    best_dict     = None

    if remaining_epochs > 0:
        (source_train_loader, labeled_train_loader,
         unlabeled_train_loader, val_loader,
         test_loader, has_target_labels) = build_loaders_for_round(
            source_dataset,
            target_dataset_labeled_init,
            target_dataset_unl_aug,
            target_dataset_val,
            target_dataset_test,
            cumulative_labeled_indices,
            args,
            source_sampler=ldm_source_sampler)

        source_train_iter    = ForeverDataIterator(source_train_loader)
        labeled_train_iter   = ForeverDataIterator(labeled_train_loader)
        unlabeled_train_iter = ForeverDataIterator(unlabeled_train_loader)


        for epoch in range(remaining_epochs):
            dynamic_threshold, loss = train(
                thresholding_module,
                source_train_iter, labeled_train_iter, unlabeled_train_iter,
                model, optimizer, lr_scheduler, epoch, args,
                global_epoch=global_epoch, baseline_mode=baseline_mode,
                has_target_labels=has_target_labels)
            global_epoch += 1
            if len(target_dataset_val) > 0:
                acc1, avg, D, _ = validate(
                    val_loader, model, args, device, num_classes)
            else:
                acc1 = 0.0
            acct, _, Dt, _ = validate(
                test_loader, model, args, device, num_classes,
                threshold=dynamic_threshold.cpu())
            _last_Dt = Dt
            if acc1 >= best_acc1 or abs(acc1 - best_acc1) < 0.001:
                best_acc_test = acct
                best_dict = Dt
            best_acc1 = max(acc1, best_acc1)
            print(f"[Phase 3 Epoch {epoch+1}/{remaining_epochs}] "
                  f"Val: {acc1:.2f} | Test: {acct:.2f} | "
                  f"TestF1: {Dt['f1']:.2f} | "
                  f"Global Epoch: {global_epoch}")
            if _probe is not None:
                _pr = _probe.compute(model); _A, _Pd, _Pdt, _Abal = _pr["A"], _pr["Pdrift"], _pr["Pdrift_true"], _pr["Abal"]; _best_f1_oracle = (_last_Dt["f1"] if _last_Dt and _last_Dt["f1"] > _best_f1_oracle else _best_f1_oracle); (_best_snd, _best_dict_snd) = ((_pr["SND"], _last_Dt) if (_last_Dt and _pr["SND"] > _best_snd) else (_best_snd, _best_dict_snd))
                _last_A = (_A, _Abal)
                print(f"[READINESS] g{global_epoch} dir={args.direction} A={_A:.4f} Abal={_Abal:.4f} "
                      f"Pdrift={_Pd:.4f} Pdrift_true={_Pdt:.4f} " f"TestF1={(_last_Dt['f1'] if _last_Dt else float('nan')):.2f} "
                      f"RankMe={_pr.get('RankMe', float('nan')):.2f} "
                      f"NucNorm={_pr.get('NucNorm', float('nan')):.4f} "
                      f"InfoMax={_pr.get('InfoMax', float('nan')):.4f} "
                      f"CorrC={_pr.get('CorrC', float('nan')):.4f} "
                      f"ATC={_pr.get('ATC', float('nan')):.4f} "
                      f"DEV={_pr.get('DEV', float('nan')):.4f} "
                      f"D={_pr['D_heads']:.4f} PAD={_pr['PAD']:.4f} SND={_pr['SND']:.4f} "
                      f"Pur{args.purity_k}={_pr.get('purity_k%d' % args.purity_k, float('nan')):.2f} "
                      f"Pur5={_pr.get('purity_k5', float('nan')):.2f} "
                      f"Pur10={_pr.get('purity_k10', float('nan')):.2f}", flush=True)

    else:
        print("[Skipping Phase 3 — no remaining epochs]")
        if round_results:
            best_acc_test = round_results[-1]['best_test_acc']
            best_dict     = round_results[-1]['best_dict']

    # ────────────────────────────────────────────────────────────────────────
    # Final summary
    # ────────────────────────────────────────────────────────────────────────

    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)

    if round_results:
        print(f"{'Round':<8} {'# Labels':<12} {'Val Acc':<12} {'Test Acc':<12} {'Test F1':<12}")
        print("-" * 58)
        for r in round_results:
            _rf1 = r['best_dict']['f1'] if r.get('best_dict') else float('nan')
            print(f"{r['round']:<8} {r['n_labeled']:<12} "
                  f"{r['best_val_acc']:<12.2f} {r['best_test_acc']:<12.2f} {_rf1:<12.2f}")
        print()

    print(f"best acc test (Phase 3): {best_acc_test:.4f}")
    if best_dict:
        print(f"best acc per class:      {best_dict['acc_per']}")
        print(f"best f1:                 {best_dict['f1']:.4f}")
        print('best f1 per: ', *best_dict['f1_per'])
        print(f"best recall:             {best_dict['recall']:.4f}")
        print(f"best precision:          {best_dict['precision']:.4f}")
    if _best_dict_snd is not None:
        print(f"best f1 (SND-selected):  {_best_dict_snd['f1']:.4f}")
    if _best_f1_oracle >= 0:
        print(f"best f1 (oracle):        {_best_f1_oracle:.4f}")

    logger.close()


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    main(args)
