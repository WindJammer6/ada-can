"""ADACAN-v4 Stage 1: top every experiment up to 5 split seeds.

Order matters: exp4_readiness must finish first because exp5_branching resumes
the checkpoints it saves. exp1/exp2 are independent and share the GPUs with it.

  nohup python scripts/run_stage1.py > /tmp/v4stage1.out 2>&1 &
"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
GPUS = ["0", "1", "2", "3"]


def run(script, label):
    print("\n[stage1] === %s ===" % label, flush=True)
    rc = subprocess.run([PY, os.path.join(ROOT, "scripts", script),
                         "--gpus", *GPUS], cwd=ROOT).returncode
    print("[stage1] %s exited rc=%d" % (script, rc), flush=True)
    return rc


if __name__ == "__main__":
    # 1a: the exp5 prefix -- must complete before branching can resume its ckpts
    run("exp4_readiness.py", "1a  readiness trajectories, seeds 3-4  (4 runs)")
    n = subprocess.run(["bash", "-c",
                        "find %s/experiments/exp4_readiness_traj -name 'ckpt_ep*.pth' | wc -l" % ROOT],
                       capture_output=True, text=True).stdout.strip()
    print("[stage1] exp4 produced %s checkpoints (expect 20)" % n, flush=True)
    if int(n or 0) < 20:
        print("[stage1] ABORT: expected 20 checkpoints (5 epochs x 2 dirs x 2 seeds)", flush=True)
        sys.exit(1)

    run("exp1_strategies.py", "1b  Table III strategies + kmeans  (46 runs)")
    run("exp2_warmup.py",     "1c  Table IV warm-up sweep         (20 runs)")
    run("exp5_branching.py",  "1d  Table VII branching, seeds 3-4 (140 runs)")
    print("\n[stage1] STAGE1_DONE", flush=True)
