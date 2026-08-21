"""
Shared experiment-runner machinery for ADACAN-v3.

A Job is a fully specified training invocation plus the metadata written to the
results CSV. run_jobs() executes them across GPUs (one worker thread per GPU),
appends a row per completed job, and is resumable: jobs whose key already
appears in the results CSV are skipped.
"""
import csv, os, re, subprocess, sys, threading, queue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

FIELDS = ["direction", "name", "strategy", "seed", "model_seed", "sel_epoch",
          "post_branch_epochs", "best_val_acc", "best_test_acc", "best_f1",
          "best_recall", "best_precision", "acc_per_class",
          "cumulative_selected_dist", "sel_A", "sel_Abal", "sel_purity", "ckpt"]
_F = r"([-+]?\d+\.?\d*)"


def _search(pat, text, cast=float):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else None


def parse_log(text):
    out = {
        "best_test_acc": _search(r"best acc test.*?([-+]?\d+\.\d+)", text),
        "best_f1":       _search(r"best f1:\s+" + _F, text),
        "best_recall":   _search(r"best recall:\s+" + _F, text),
        "best_precision": _search(r"best precision:\s+" + _F, text),
        "best_val_acc":  _search(r"best_acc_val\s*=\s*" + _F, text),
    }
    m = re.search(r"best acc per[^\n]*?:?\s*(.+?)(?:\nbest f1|\Z)", text, re.DOTALL)
    out["acc_per_class"] = ";".join(re.findall(_F, m.group(1))[:9]) if m else ""
    d = re.findall(r"Cumulative selected dist:\s*(\{[^}]*\})", text)
    out["cumulative_selected_dist"] = d[-1] if d else ""
    # readiness at the last probe tick before selection
    ticks = re.findall(r"\[READINESS\] g(\d+) dir=\w+ A=([\d.]+) Abal=([\d.]+).*?"
                       r"Pur\d+=([\d.nan]+)", text)
    if ticks:
        g, A, Ab, Pu = ticks[-1]
        out["sel_A"], out["sel_Abal"] = float(A), float(Ab)
        try:
            out["sel_purity"] = float(Pu)
        except ValueError:
            out["sel_purity"] = ""
    else:
        out["sel_A"] = out["sel_Abal"] = out["sel_purity"] = ""
    return out


def load_done(results_csv):
    done = set()
    if os.path.exists(results_csv):
        with open(results_csv, newline="") as f:
            for r in csv.DictReader(f):
                # a row with no metrics is a crashed run, not a completed one --
                # treat it as not-done so the next invocation retries it
                if not (r.get("best_f1") or "").strip():
                    continue
                done.add((r["direction"], r["name"], int(r["seed"])))
    return done


def _append(results_csv, row, lock):
    with lock:
        new = not os.path.exists(results_csv)
        os.makedirs(os.path.dirname(results_csv), exist_ok=True)
        with open(results_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def run_jobs(jobs, results_csv, gpus=(1, 2, 3), dry_run=False, marker="DONE"):
    """jobs: list of dicts with keys {direction, name, seed, args (list), meta (dict)}"""
    done = load_done(results_csv)
    q = queue.Queue()
    n = 0
    for j in jobs:
        key = (j["direction"], j["name"], j["seed"])
        if key in done:
            print(f"skip (done): {key}")
            continue
        q.put(j); n += 1
    print(f"queued {n} jobs across GPUs {list(gpus)}", flush=True)
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                log_dir = os.path.join(os.path.dirname(results_csv), "logs")
                os.makedirs(log_dir, exist_ok=True)
                log_path = os.path.join(
                    log_dir, f"{j['direction']}_{j['name']}_seed{j['seed']}.log")
                cmd = [PY, "-m", "ada_can.train"] + j["args"]
                if dry_run:
                    print(f"[gpu{gpu}] {' '.join(cmd)}")
                    continue
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
                print(f"[gpu{gpu}] START {j['direction']}/{j['name']} seed{j['seed']}",
                      flush=True)
                with open(log_path, "w") as lf:
                    rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf,
                                        stderr=subprocess.STDOUT).returncode
                met = parse_log(open(log_path, errors="replace").read())
                row = dict(direction=j["direction"], name=j["name"], seed=j["seed"],
                           model_seed=42, **j.get("meta", {}), **met)
                _append(results_csv, row, lock)
                print(f"[gpu{gpu}] DONE  {j['direction']}/{j['name']} seed{j['seed']} "
                      f"rc={rc} F1={met['best_f1']}", flush=True)
            except Exception as e:
                print(f"[gpu{gpu}] ERROR {j.get('name')}: {e}", flush=True)
            finally:
                q.task_done()

    ts = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(marker, flush=True)
