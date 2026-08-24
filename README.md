# Model Readiness for Active Domain Adaptation on Wafer Map Defects

Active domain adaptation on wafer maps with a CAN backbone, studying **when** a learner is
ready for model-dependent sample acquisition. Transfers run in both directions between
WM-811K and MixedWM38.

## 1. Requirements

```
pip install -r requirements.txt
```

Our code primarily relies on torch 2.9.1 with CUDA.

## 2. Data Preparation

The datasets used are [WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) and
[MixedWM38](https://github.com/Junliangwangdhu/WaferMap).

All images are resized to 64x64 and stored as `.npz` archives with `data` and `label` arrays,
in `data/wm811k-64.npz` and `data/mixed2m38-64-single.npz`. The conversion scripts are in
`data/`. Point `--data-root` at the folder holding them.

Both datasets use the same 9 classes: `Center, Donut, Edge-Loc, Edge-Ring, Loc, Random,
Scratch, Near-full, None`. WM-811K has 172,950 samples (85% `None`); MixedWM38 has 8,015.

## 3. Training

ResNet34 is the default backbone. To run a single adaptation:

```
python -m ada_can.train -d wm -a resnet34 --epochs 100 -i 100 \
    --num-samples-per-class 1 --budget 18 --rounds 2 --adapt-epochs 20 \
    --strategy clue --direction forward --split-seed 0
```

`-d` is the dataset, `-a` the backbone, `--epochs` total epochs, `-i` iterations per epoch,
`--budget` target labels to acquire, `--rounds` acquisition rounds, `--strategy` the query
strategy, and `--direction` either `forward` (WM-811K to MixedWM38) or `reverse`.

Available strategies: `random`, `entropy`, `margin`, `conf_low`, `kmeans`, `coreset`,
`kcenter`, `badge`, `clue`, `lamda`, `diana`.

For the baseline with no acquisition, set `--budget 0 --rounds 0`.

After execution the model prints ACC, F1, Precision and Recall.

## 4. Experiments

Each experiment has a runner that fills all GPUs and writes `results.csv`, `logs/` and
`runs/` under `experiments/`. Add `--dry-run` to preview jobs without executing.

```
python scripts/exp1_strategies.py --gpus 0 1 2 3    # strategy comparison
python scripts/exp2_warmup.py     --gpus 0 1 2 3    # warm-up sweep
python scripts/exp3_curricula.py  --gpus 0 1 2 3    # per-round strategy schedules
python scripts/exp4_readiness.py  --gpus 0 1 2 3    # readiness trajectories
python scripts/exp5_branching.py  --gpus 0 1 2 3    # checkpoint branching
```

`exp4_readiness` must run before `exp5_branching`: it saves the checkpoints that each branch
resumes from. To run everything in dependency order:

```
nohup python scripts/run_stage1.py > stage1.out 2>&1 &
```

Runs are resumable — re-invoking a runner skips completed rows and retries failed ones.

`exp3_curricula` varies the strategy between acquisition rounds (`rand_then_clue`,
`clue_then_rand`) against fixed-strategy controls, via `--round-strategies`. It is not part of
the stage-1 chain and is already complete; re-invoking it skips all 40 runs.

## Acknowledgment

The code is based on [TLlib](https://github.com/thuml/Transfer-Learning-Library) and the CAN
reference implementation in `original_can/`.
