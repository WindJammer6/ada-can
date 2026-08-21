import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _orchestrator import run_jobs, ROOT

DIRECTIONS = ("forward", "reverse")
SEEDS = (0, 1, 2, 3, 4)

EXP = os.path.join(ROOT, "experiments", "exp3_curricula")

# Same protocol as exp1: 9 initial + 2 x 9 acquired = 27 target labels.
BASE = ("-d wm -a resnet34 --epochs 100 -i 100 --warmup-epochs 5 "
        "--num-samples-per-class 1 --budget 18 --rounds 2 --adapt-epochs 20").split()

# arm -> (extra flags, strategy label written to results.csv)
# The two curriculum arms switch strategy between round 0 and round 1 via
# --round-strategies; the two fixed arms are the controls they are read against.
ARMS = [
    ("random",         ["--strategy", "random"], "random"),
    ("clue",           ["--strategy", "clue"],   "clue"),
    ("rand_then_clue", ["--strategy", "random", "--round-strategies", "random,clue"],
     "curriculum"),
    ("clue_then_rand", ["--strategy", "clue", "--round-strategies", "clue,random"],
     "curriculum"),
]


def build():
    jobs = []
    for d in DIRECTIONS:
        for name, extra, strat in ARMS:
            for s in SEEDS:
                lr = os.path.join(EXP, "runs", d, name, "split%d" % s)
                jobs.append(dict(
                    direction=d, name=name, seed=s,
                    args=BASE + extra + ["--direction", d, "--seed", "42",
                                         "--split-seed", str(s), "--log-root", lr],
                    meta=dict(strategy=strat, sel_epoch="", post_branch_epochs="", ckpt="")))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_jobs(build(), os.path.join(EXP, "results.csv"),
             gpus=a.gpus, dry_run=a.dry_run, marker="EXP3_CURRICULA_DONE")
