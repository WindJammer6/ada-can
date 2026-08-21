"""
Dataset construction, transforms and per-round DataLoader assembly for ADA-CAN.

Ported from self_training_clue/utils_.py (x_u_split, transforms, ImageDataset2,
get_dataset_clue) and the monolith's build_loaders_for_round. Behaviour is
byte-for-byte identical to the monolith, with two behaviour-preserving changes:

  1. npz files are loaded from ``data_root`` (default: ``<ADACAN-main>/data``)
     instead of the current working directory. The bytes loaded are identical.
  2. get_dataset_clue returns one extra value at the end,
     ``target_dataset_labeled_init_plain`` (the initial labeled target set under
     the plain/test transform), needed by the DiaNA and PDADA samplers. It is
     constructed last and uses no RNG, so the RNG stream is unaffected.
"""
import os
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset, ConcatDataset
from timm.data.auto_augment import auto_augment_transform, rand_augment_transform

# Default data directory: <ADACAN-main>/data  (this file lives in <ADACAN-main>/ada_can/)
DEFAULT_DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

CLASS_NAMES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring',
               'Loc', 'Random', 'Scratch', 'Near-full', 'none']


def x_u_split(num_samples_per_class, num_classes, labels, seed=0):
    """
    Construct labeled and unlabeled subsets, where the labeled subset is class balanced. Note that the resulting
    subsets are **deterministic** with the same random seed.
    """
    labels = np.array(labels)
    assert num_samples_per_class * num_classes <= len(labels)
    random_state = np.random.RandomState(seed)

    # labeled subset
    labeled_idxes = []
    for i in range(num_classes):
        ith_class_idxes = np.where(labels == i)[0]
        if len(ith_class_idxes) < num_samples_per_class:
            ith_class_idxes = random_state.choice(ith_class_idxes, len(ith_class_idxes), False)
        else:
            ith_class_idxes = random_state.choice(ith_class_idxes, num_samples_per_class, False)
        labeled_idxes.extend(ith_class_idxes)

    # unlabeled subset
    unlabeled_idxes = [i for i in range(len(labels)) if i not in labeled_idxes]
    return labeled_idxes, unlabeled_idxes


def get_train_transform2(resizing='default', random_horizontal_flip=True, auto_augment=None):
    transforms = []
    if random_horizontal_flip:
        transforms.append(T.RandomHorizontalFlip())
    if auto_augment:
        aa_params = dict(
            translate_const=int(64 * 0.45),
            img_mean=tuple([min(255, round(255 * x)) for x in [0.5]]),
            interpolation=Image.BILINEAR
        )
        auto_augment = "rand-m5-n2-mstd1"
        if auto_augment.startswith('rand'):
            transforms.append(rand_augment_transform(auto_augment, aa_params))
        else:
            transforms.append(auto_augment_transform(auto_augment, aa_params))
    transforms.extend([
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])
    return T.Compose(transforms)


def get_val_transform2(resizing='default'):
    return T.Compose([
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])


def get_test_transform2(resizing='default'):
    return T.Compose([
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])


class ImageDataset2(Dataset):
    def __init__(
        self,
        resolution,
        data,
        classes=None,
        shard=0,
        num_shards=1,
        random_crop=False,
        random_flip=True,
        transform=None, target_transform=None,
        num_classes=None
    ):
        super().__init__()
        self.resolution = resolution
        self.data = data
        self.local_classes = None if classes is None else classes[shard:][::num_shards]
        self.random_crop = random_crop
        self.transform = transform
        self.target_transform = target_transform
        self.random_flip = random_flip
        self.num_classes = num_classes

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img = self.data[index]
        img = Image.fromarray(img)
        # Convert grayscale to RGB for models expecting 3 channels
        if img.mode == 'L':
            img = img.convert('RGB')
        target = self.local_classes[index]

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


def get_dataset_clue(dataset_name, num_samples_per_class,
                     labeled_train_transform, val_transform,
                     unlabeled_train_transform=None, seed=0,
                     data_root=DEFAULT_DATA_ROOT, direction='forward'):
    """
    Like get_dataset() but also returns the plain (un-augmented) unlabeled pool
    and the raw numpy arrays needed for active selection. Plus, at the very end,
    target_dataset_labeled_init_plain (initial labeled target under plain
    transform) for the DiaNA/PDADA samplers.

    Returns
    -------
    source_dataset, target_dataset_labeled,
    target_dataset_val, target_dataset_unl_aug,
    target_dataset_unl_plain, target_dataset_test,
    source_save, target_save,
    target_unl_data, target_unl_labels,
    target_dataset_labeled_init_plain
    """
    if unlabeled_train_transform is None:
        unlabeled_train_transform = labeled_train_transform

    if dataset_name == 'wm':
        wm = np.load(os.path.join(data_root, 'wm811k-64.npz'))
        mw = np.load(os.path.join(data_root, 'mixed2m38-64-single.npz'))
        class_names  = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring',
                        'Loc', 'Random', 'Scratch', 'Near-full', 'none']
        num_classes  = len(class_names)

        # direction selects which dataset is the (labeled) source domain and
        # which is the target domain that ADA selects from.
        #   forward  : WM811K  -> MixedWM38   (the ADA-CAN default)
        #   reverse  : MixedWM38 -> WM811K    (the original CAN repo's wiring)
        if direction == 'forward':
            source, source_label = wm['data'], wm['label']
            target, target_label = mw['data'], mw['label']
        elif direction == 'reverse':
            source, source_label = mw['data'], mw['label']
            target, target_label = wm['data'], wm['label']
        else:
            raise ValueError(f"direction must be 'forward' or 'reverse', got {direction}")

        # Split 1: labeled vs rest
        if num_samples_per_class > 0:
            labeled_idxes, unlabeled_idxes = x_u_split(
                num_samples_per_class, num_classes, target_label, seed=seed)
            target_l       = target[labeled_idxes]
            target_label_l = target_label[labeled_idxes]
            target         = target[unlabeled_idxes]
            target_label   = target_label[unlabeled_idxes]
        else:
            target_l = np.empty((0, *target.shape[1:]), dtype=target.dtype)
            target_label_l = np.empty((0,), dtype=target_label.dtype)

        # Split 2: val vs unlabeled pool
        labeled_idxes, unlabeled_idxes = x_u_split(
            3, num_classes, target_label, seed=seed)
        target_val       = target[labeled_idxes]
        target_label_val = target_label[labeled_idxes]

        # ← keep these as raw arrays for CLUE / ADA samplers
        target_unl_data   = target[unlabeled_idxes]
        target_unl_labels = target_label[unlabeled_idxes]

        source_dataset = ImageDataset2(
            64, source, classes=source_label,
            transform=labeled_train_transform, num_classes=num_classes)
        target_dataset_labeled = ImageDataset2(
            64, target_l, classes=target_label_l,
            transform=labeled_train_transform, num_classes=num_classes)
        target_dataset_val = ImageDataset2(
            64, target_val, classes=target_label_val,
            transform=val_transform, num_classes=num_classes)
        target_dataset_unl_aug = ImageDataset2(
            64, target_unl_data, classes=target_unl_labels,
            transform=unlabeled_train_transform, num_classes=num_classes)
        # Plain = no augmentation — for CLUE embedding extraction
        target_dataset_unl_plain = ImageDataset2(
            64, target_unl_data, classes=target_unl_labels,
            transform=get_test_transform2(), num_classes=num_classes)
        target_dataset_test = ImageDataset2(
            64, target_unl_data, classes=target_unl_labels,
            transform=get_test_transform2(), num_classes=num_classes)

        # save_feat subsets
        labeled_idxes2, _ = x_u_split(400, num_classes, source_label, seed=seed)
        source_save = ImageDataset2(
            64, source[labeled_idxes2], classes=source_label[labeled_idxes2],
            transform=val_transform, num_classes=num_classes)
        labeled_idxes2, _ = x_u_split(
            min(400, len(target_unl_labels) // num_classes),
            num_classes, target_unl_labels, seed=0)
        target_save = ImageDataset2(
            64, target_unl_data[labeled_idxes2],
            classes=target_unl_labels[labeled_idxes2],
            transform=val_transform, num_classes=num_classes)

        # NEW (additive, RNG-free): initial labeled target under the plain
        # transform, for DiaNA/PDADA labeled-anchor feature extraction.
        target_dataset_labeled_init_plain = ImageDataset2(
            64, target_l, classes=target_label_l,
            transform=get_test_transform2(), num_classes=num_classes)

        return (source_dataset, target_dataset_labeled,
                target_dataset_val, target_dataset_unl_aug,
                target_dataset_unl_plain, target_dataset_test,
                source_save, target_save,
                target_unl_data, target_unl_labels,
                target_dataset_labeled_init_plain)

    raise NotImplementedError("get_dataset_clue only implemented for 'wm' dataset")


class PseudoLabeledSubset(Dataset):
    """Wrap a pool dataset (ImageDataset2 under a MultipleApply train transform),
    returning each chosen item's augmented image but with a PSEUDO-label substituted
    for the true label. Yields the same ((weak, strong), label) structure as the
    labeled target loader, so CBE pseudo-fill samples can be ConcatDataset'd straight
    into the labeled loader. Items are re-augmented every epoch via the pool's
    transform (the chosen indices/labels themselves are recomputed per epoch by
    cbe.select_cbfill)."""

    def __init__(self, pool_dataset, items):
        # items: list of (global_pool_idx, pseudo_label)
        self.pool = pool_dataset
        self.indices = [int(i) for i, _ in items]
        self.pseudo = [int(y) for _, y in items]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        img, _ = self.pool[self.indices[k]]   # ((weak, strong), true_label)
        return img, self.pseudo[k]            # substitute the pseudo-label


def build_combined_labeled(target_dataset_labeled_init, target_dataset_unl_aug,
                           cumulative_labeled_indices, cbe_dataset=None):
    """Assemble the labeled-target training set: initial labeled ∪ actively-selected
    pool subset (∪ CBE pseudo-labeled fill, when provided). Returns
    (combined_labeled, has_target_labels).

    With cbe_dataset=None this is byte-identical to the original
    build_loaders_for_round assembly (same dataset objects, same wrapping)."""
    has_init = len(target_dataset_labeled_init) > 0
    has_clue = len(cumulative_labeled_indices) > 0
    has_target_labels = has_init or has_clue

    parts = []
    if has_init:
        parts.append(target_dataset_labeled_init)
    if has_clue:
        parts.append(Subset(target_dataset_unl_aug,
                            np.array(cumulative_labeled_indices, dtype=int)))

    if not parts:
        # No real target labels. Dummy placeholder only so
        # DataLoader/ForeverDataIterator does not crash; its labels MUST NOT be
        # used in train().
        return Subset(target_dataset_unl_aug, [0, 1]), has_target_labels

    if cbe_dataset is not None and len(cbe_dataset) > 0:
        parts = parts + [cbe_dataset]

    combined = parts[0] if len(parts) == 1 else ConcatDataset(parts)
    return combined, has_target_labels


def build_loaders_for_round(
        source_dataset,
        target_dataset_labeled_init,
        target_dataset_unl_aug,
        target_dataset_val,
        target_dataset_test,
        cumulative_labeled_indices,
        args,
        source_sampler=None):
    """
    Build DataLoaders for one adapt round (or Phase 3).

    source_sampler: optional torch Sampler for the source loader (used by LDM to
    re-weight source minibatches). When None, the source loader uses uniform
    shuffle as before (so non-LDM runs are byte-unaffected).

    Labeled loader   = initial labeled set  UNION  cumulative selected subset
    Unlabeled loader = everything in target_dataset_unl_aug NOT yet selected

    Handles all empty combinations safely:
      - No initial labels + no selected  → dummy single-sample loader
      - No initial labels + some selected → selected subset only
      - Some initial    + no selected    → initial only
      - Some initial    + some selected  → ConcatDataset
    """
    all_pool_indices  = np.arange(len(target_dataset_unl_aug))
    selected_set      = set(cumulative_labeled_indices)
    unlabeled_indices = np.array([i for i in all_pool_indices
                                  if i not in selected_set])

    combined_labeled, has_target_labels = build_combined_labeled(
        target_dataset_labeled_init, target_dataset_unl_aug,
        cumulative_labeled_indices)

    unlabeled_subset = Subset(target_dataset_unl_aug, unlabeled_indices)

    # Use num_workers=0 for tiny labeled sets to avoid spawning workers for 1 sample
    labeled_num_workers = args.workers if len(combined_labeled) > 2 else 0

    if source_sampler is not None:
        source_train_loader = DataLoader(
            source_dataset,
            batch_size=args.batch_size,
            sampler=source_sampler, num_workers=args.workers, drop_last=True)
    else:
        source_train_loader = DataLoader(
            source_dataset,
            batch_size=args.batch_size,
            shuffle=True, num_workers=args.workers, drop_last=True)

    labeled_train_loader = DataLoader(
        combined_labeled,
        batch_size=min(args.batch_size, len(combined_labeled)),
        shuffle=True, num_workers=labeled_num_workers, drop_last=False)

    unlabeled_train_loader = DataLoader(
        unlabeled_subset,
        batch_size=args.batch_size,
        shuffle=True, num_workers=args.workers, drop_last=True)

    if len(target_dataset_val) > 0:
        val_loader = DataLoader(
            target_dataset_val,
            batch_size=min(args.batch_size, len(target_dataset_val)),
            shuffle=False, num_workers=args.workers)
    else:
        val_loader = None

    # ------------------------------------------------------------
    # Test loader excluding selected samples
    # ------------------------------------------------------------
    # target_dataset_test, target_dataset_unl_aug, and target_dataset_unl_plain
    # are all indexed from the same target_unl_data array, so
    # cumulative_labeled_indices can also remove selected samples from the test set.
    assert len(target_dataset_test) == len(target_dataset_unl_aug), (
        "target_dataset_test and target_dataset_unl_aug must have the same "
        "index space for selected-index exclusion to be valid."
    )

    test_indices = np.array([
        i for i in all_pool_indices
        if i not in selected_set
    ], dtype=int)

    test_subset = Subset(target_dataset_test, test_indices)

    test_loader = DataLoader(
        test_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    print(
        f"  Test samples after excluding CLUE-selected: "
        f"{len(test_subset)} / {len(target_dataset_test)} "
        f"(removed {len(selected_set)})"
    )

    return (source_train_loader, labeled_train_loader,
            unlabeled_train_loader, val_loader, test_loader,
            has_target_labels)
