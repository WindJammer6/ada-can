import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _orchestrator import run_jobs, ROOT

DIRECTIONS = ("forward", "reverse")

EXP = os.path.join(ROOT, "experiments", "exp2_warmup")

# Budget-matched 27-label control, varying only the warm-up length.
# rounds=0, so these never enter Phase 2. warmup5 == baseline_3shot (run in exp1).
BASE = ("-d wm -a resnet34 --epochs 100 -i 100 --num-samples-per-class 3 "
        "--budget 0 --rounds 0 --adapt-epochs 20").split()
WARMUPS = (0, 10, 20, 40, 60)
SEEDS = (3, 4)


def build():
    jobs = []
    for d in DIRECTIONS:
        for w in WARMUPS:
            for s in SEEDS:
                name = "warmup%d" % w
                lr = os.path.join(EXP, "runs", d, name, "split%d" % s)
                jobs.append(dict(
                    direction=d, name=name, seed=s,
                    args=BASE + ["--warmup-epochs", str(w), "--strategy", "clue",
                                 "--direction", d, "--seed", "42",
                                 "--split-seed", str(s), "--log-root", lr],
                    meta=dict(strategy="clue", sel_epoch="", post_branch_epochs="", ckpt="")))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_jobs(build(), os.path.join(EXP, "results.csv"),
             gpus=a.gpus, dry_run=a.dry_run, marker="EXP2_WARMUP_DONE")
