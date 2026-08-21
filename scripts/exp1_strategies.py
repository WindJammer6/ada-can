import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _orchestrator import run_jobs, ROOT

DIRECTIONS = ("forward", "reverse")

EXP = os.path.join(ROOT, "experiments", "exp1_strategies")

# v2 protocol: 9 initial + 2 x 9 acquired = 27 target labels over 100 epochs.
ACQ = ("-d wm -a resnet34 --epochs 100 -i 100 --warmup-epochs 5 "
       "--num-samples-per-class 1 --budget 18 --rounds 2 --adapt-epochs 20").split()
# Budget-matched control: 27 initial labels, no acquisition.
NOACQ = ("-d wm -a resnet34 --epochs 100 -i 100 --warmup-epochs 5 "
         "--num-samples-per-class 3 --budget 0 --rounds 0 --adapt-epochs 20").split()

# arm -> (strategy, base, seeds needed)
# random and clue already have seeds 0-4 in v2, so they are absent here.
TOPUP = (3, 4)
ARMS = [
    ("baseline_3shot", "clue",     NOACQ, TOPUP),
    ("entropy",        "entropy",  ACQ,   TOPUP),
    ("badge",          "badge",    ACQ,   TOPUP),
    ("lamda",          "lamda",    ACQ,   TOPUP),
    ("diana",          "diana",    ACQ,   TOPUP),
    ("margin",         "margin",   ACQ,   TOPUP),
    ("conf_low",       "conf_low", ACQ,   TOPUP),
    ("div",            "kcenter",  ACQ,   TOPUP),
    ("coreset",        "coreset",  ACQ,   TOPUP),
    # the missing Table III row: no v2 counterpart, so all five seeds are new
    ("kmeans",         "kmeans",   ACQ,   (0, 1, 2, 3, 4)),
]


def build():
    jobs = []
    for d in DIRECTIONS:
        for name, strat, base, seeds in ARMS:
            for s in seeds:
                lr = os.path.join(EXP, "runs", d, name, "split%d" % s)
                jobs.append(dict(
                    direction=d, name=name, seed=s,
                    args=base + ["--strategy", strat, "--direction", d,
                                 "--seed", "42", "--split-seed", str(s),
                                 "--log-root", lr],
                    meta=dict(strategy=strat, sel_epoch="", post_branch_epochs="", ckpt="")))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run_jobs(build(), os.path.join(EXP, "results.csv"),
             gpus=a.gpus, dry_run=a.dry_run, marker="EXP1_STRATEGIES_DONE")
