import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _orchestrator import run_jobs, ROOT

DIRECTIONS = ("forward", "reverse")

EXP = os.path.join(ROOT, "experiments", "exp4_readiness_traj")
CKPT_AT = "5,10,20,50,100"
SEEDS = (3, 4)          # seeds 0-2 carried over from ADACAN-v3

# Pure-training trajectory: 9 initial labels, NO acquisition, 100 epochs, probe on.
# The checkpoints saved here are the branch points for exp5.
BASE = ("-d wm -a resnet34 --epochs 100 -i 100 --warmup-epochs 5 "
        "--num-samples-per-class 1 --budget 0 --rounds 0 "
        "--log-readiness on --purity-k 20 --purity-per-class 150").split()


def build():
    jobs = []
    for d in DIRECTIONS:
        for s in SEEDS:
            lr = os.path.join(EXP, "runs", d, "seed%d" % s)
            jobs.append(dict(
                direction=d, name="prefix", seed=s,
                args=BASE + ["--save-checkpoints-at", CKPT_AT, "--direction", d,
                             "--seed", "42", "--split-seed", str(s), "--log-root", lr],
                meta=dict(strategy="baseline", sel_epoch="", post_branch_epochs="",
                          ckpt=os.path.join(lr, "checkpoints"))))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_jobs(build(), os.path.join(EXP, "results.csv"),
             gpus=a.gpus, dry_run=a.dry_run, marker="EXP4_READINESS_DONE")
