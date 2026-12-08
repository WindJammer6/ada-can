# Model Readiness for Active Domain Adaptation on Wafer Map Defects

Active domain adaptation on wafer maps with a CAN backbone, studying **when** a learner is
ready for model-dependent sample acquisition. Transfers run in both directions between
WM-811K and MixedWM38

Refer to the CAN paper here: https://ieeexplore.ieee.org/document/10904900/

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

## Note to self
To improve generalisability:
- need test on other datasets (other than wafer map datasets) to see if the model readiness controller is generalisable
- need try on other DA methods other than CAN algorithm oso to test generalisability

- Also try out PAD (from this paper: "[need find paper source for this]") and SND (from this paper: "[need find paper source for this]") as controllers full runs, and test AWUS (from this paper: "Active learning via adaptive weighted uncertainty sampling applied to additive manufacturing") and MSO (from this paper: "[need find paper source for this]") on their spearman correlation

- Need continue running the experiments for these:
*1*
Do rand -> coreset rand->entropy

- To see if supports the model dependent and model independent distinction

- And do also coreset-> entropy and entropy->coreset to see if supports the uncertainty-diversity/diversity-uncertainty idea
