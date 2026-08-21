import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _orchestrator import run_jobs, ROOT

DIRECTIONS = ("forward", "reverse")

EXP4 = os.path.join(ROOT, "experiments", "exp4_readiness_traj")
EXP = os.path.join(ROOT, "experiments", "exp5_branching")

CHECKPOINTS = (5, 10, 20, 50, 100)
STRATEGIES = ("random", "kmeans", "coreset", "entropy", "margin", "badge", "clue")
SEEDS = (3, 4)          # seeds 0-2 carried over from ADACAN-v3
POST_BRANCH_EPOCHS = 20
POOL_CAP = 20000

# Every strategy at a given (direction, seed, epoch) resumes the SAME checkpoint,
# so model state, labelled set and unlabelled pool are identical across the row.
BASE = ("-d wm -a resnet34 --epochs 100 -i 100 --warmup-epochs 5 "
        "--num-samples-per-class 1 --budget 9 --rounds 0").split()


def build():
    jobs, missing = [], []
    for d in DIRECTIONS:
        for s in SEEDS:
            ck_dir = os.path.join(EXP4, "runs", d, "seed%d" % s, "checkpoints")
            for e in CHECKPOINTS:
                ck = os.path.join(ck_dir, "ckpt_ep%03d.pth" % e)
                if not os.path.exists(ck):
                    missing.append(ck); continue
                for m in STRATEGIES:
                    lr = os.path.join(EXP, "runs", d, "%s_ep%d" % (m, e), "seed%d" % s)
                    jobs.append(dict(
                        direction=d, name="%s_ep%d" % (m, e), seed=s,
                        args=BASE + ["--resume-from", ck, "--branch-strategy", m,
                                     "--post-branch-epochs", str(POST_BRANCH_EPOCHS),
                                     "--select-pool-cap", str(POOL_CAP),
                                     "--direction", d, "--seed", "42",
                                     "--split-seed", str(s), "--log-root", lr],
                        meta=dict(strategy=m, sel_epoch=e,
                                  post_branch_epochs=POST_BRANCH_EPOCHS, ckpt=ck)))
    if missing:
        print("WARNING: %d checkpoint(s) missing - run exp4_readiness.py first." % len(missing))
        for p in missing[:3]:
            print("   ", p)
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_jobs(build(), os.path.join(EXP, "results.csv"),
             gpus=a.gpus, dry_run=a.dry_run, marker="EXP5_BRANCHING_DONE")
