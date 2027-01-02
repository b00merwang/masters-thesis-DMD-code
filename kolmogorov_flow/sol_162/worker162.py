"""Code 162: one GPU job. It works on one network after the other until its time is over, so the GPU is never idle, and there are never
more jobs than networks to work on. A network belongs to one job at a time (a folder in locks/). Training continues from its last
checkpoint; near the end of the job it is stopped right after a checkpoint, so no computing is lost.
Usage, from the folder sol_diffusion: python ../sol_162/worker162.py     (submitted by job162.sbatch and by itself)"""
import os
import signal
import subprocess
import sys
import time

from select162 import ROOT, fno_file, folder, needs, score

KINDS, MOST = ("reservoir", "unet", "diffusion", "fno"), int(os.environ.get("MOST", 10))
PRIVATE = 6
JOB = os.environ["SLURM_JOB_ID"]
LONG, SHORT = 240, 150                                               # minutes: short jobs fit into gaps of the queue
CLOCK = {"end": float(os.environ.get("SLURM_JOB_END_TIME", time.time() + 60 * SHORT)), "asked": 0.0}
GPUS = "a100_80|a100_40|h100"                                        # 40 GB: only U-Net and diffusion model, as in Code 157
WAIT = float(os.environ.get("WAIT", 20))
LOCKS, CARRIED, DATA = f"{ROOT}/locks", f"{ROOT}/kf128_carried.h5", "kf128_trainval.h5"


def queue(*a): return subprocess.run(["squeue", "-h", "-u", os.environ["USER"], *a], capture_output=True, text=True, check=True).stdout.split()
def left():
    """seconds until 3 minutes before the end of the job, asked again every minute: a job starts with its minimum time (--time-min) and gets more just after its start"""
    if time.time() - CLOCK["asked"] > 60:
        CLOCK["asked"] = time.time()
        try: CLOCK["end"] = time.mktime(time.strptime(subprocess.run(["squeue", "-h", "-j", JOB, "-o", "%e"], capture_output=True, text=True, check=True, timeout=50).stdout.strip(), "%Y-%m-%dT%H:%M:%S"))
        except (ValueError, OSError, subprocess.SubprocessError): pass                                  # no answer: the last known end
    return CLOCK["end"] - 180 - time.time()


def small_gpu():
    """True on a GPU with less than 70 GB"""
    o = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.get_device_properties(0).total_memory)"], capture_output=True, text=True, check=True).stdout
    return float(o) < 70e9


def name(t): return f"{t[0]}_{t[1]}_{t[2]:g}_s{t[3]}"


def served(kind): return max([os.path.getmtime(f"{LOCKS}/{d}") for d in os.listdir(LOCKS) if d.startswith((kind + "_", "old_" + kind + "_"))], default=0)


def open_tasks():
    """what is needed, one entry per network, the kinds in turn; first the kind whose last start is the longest ago"""
    lists = []
    for kind in sorted(KINDS, key=served):
        seen = {}
        for t in needs(kind): seen.setdefault(name(t), t)
        lists.append(list(seen.values()))
    return [l[i] for i in range(max(map(len, lists))) for l in lists if i < len(l)]


def owner(t):
    try: return open(f"{LOCKS}/{name(t)}/job").read().strip() or None                           # empty: just being written
    except FileNotFoundError: return None


def claim(small=False):
    alive = queue("-t", "R", "-o", "%A")
    for t in open_tasks():
        if small and t[0] in ("fno", "reservoir"): continue
        if t[0] == "reservoir" and left() < 10800: continue                                  # its largest single steps need a long job
        d = f"{LOCKS}/{name(t)}"
        if os.path.isdir(d):
            j = owner(t)
            if j is not None and j not in alive: alive = queue("-t", "R", "-o", "%A")                 # it may have started since the last look
            if j in alive or (j is None and time.time() - os.path.getmtime(d) < 120): continue
            try: os.rename(d, f"{LOCKS}/old_{name(t)}_{JOB}_{time.time_ns()}")
            except OSError: continue
        try: os.mkdir(d)
        except FileExistsError: continue
        with open(d + "/job", "w") as f: f.write(JOB)
        time.sleep(WAIT)
        if owner(t) == JOB: return t                                                            # two jobs that start together: only the last writer keeps it


def release(t):
    if owner(t) == JOB: os.rename(f"{LOCKS}/{name(t)}", f"{LOCKS}/old_{name(t)}_{JOB}_{time.time_ns()}")


def run(args, checkpoint=None, program=None, env=None):
    """True if the command finished; False if the time was over"""
    p = subprocess.Popen([program or sys.executable, *args], start_new_session=True, env=env); last, gap, mine = None, 700.0, False
    stamp = lambda: os.path.getmtime(checkpoint) if checkpoint and os.path.exists(checkpoint) else None
    last = stamp()
    while p.poll() is None:
        time.sleep(10); now = stamp(); rest = left(); fresh = now is not None and now != last
        if fresh:
            if mine: gap = 1.05 * (now - last)                                                  # only between two saves of this job, not since the save of the job before
            last, mine = now, True
        if rest < 0 or (fresh and rest < gap):
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(60)
            except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
            print(f"stopped with {rest / 60:.0f} minutes left", flush=True); return False
    if p.returncode: raise RuntimeError(f"{args} ended with code {p.returncode}")
    return True


def work(t):
    kind, tag, k, seed, sampling = t
    env = {n: v for n, v in os.environ.items() if n not in ("LD_PRELOAD", "LD_LIBRARY_PATH")}           # for MATLAB
    if kind == "reservoir":
        o = f"{ROOT}/reservoir"; ok = run(["../sol_162/reservoir162.sh", tag, str(seed)], f"{o}/state_162.mat", "/bin/bash", env)
        if ok and tag == "finish": open(o + "/done.txt", "w").close()
        return ok
    if kind == "fno":
        f = fno_file(tag, k, seed); m, w = tag[1:].split("_w")
        if not run(["../sol_162/fno162.sh", "train", m, w, f"{k:.12g}", str(seed)], f[:-4] + "_ckpt.mat", "/bin/bash", env): return False
        if not os.path.exists(f): raise RuntimeError("MATLAB ended without a result")
        return True
    d = folder(kind, tag, k, seed); os.makedirs(d, exist_ok=True); n = ["../sol_162/nets162.py"]
    if not os.path.exists(d + "/model.pt"):
        if not run([*n, "train", kind, "--carried", CARRIED, "--data", DATA, "--lr", tag, "--steps", str(k), "--seed", str(seed), "--out", d], d + "/checkpoint.pt"): return False
    if kind == "unet":
        return all(run([*n, "forecast", kind, "--carried", CARRIED, "--models", d + "/model.pt", "--data", DATA, "--run", str(r), "--scores_only", "--out", f"{d}/holdout_run{r}"]) for r in (8, 9))
    if sampling and score(kind, tag, k, seed, sampling) is None:
        return run([*n, "select", kind, "--carried", CARRIED, "--model", d + "/model.pt", "--data", DATA, "--split", "holdout", "--steps", str(sampling), "--out", f"{d}/select_s{sampling}.json"])
    return True


def more_jobs(leaving):
    """as many jobs as there are networks to work on, at most MOST; up to PRIVATE of them on idle GPUs of other groups (general/private: can be cancelled by the owners)"""
    have = len(queue("-n", "kf162_work", "-o", "%A")) - leaving; tasks = open_tasks(); want = min(MOST, len(tasks)); kinds = {t[0] for t in tasks}
    gpus = GPUS if kinds & {"unet", "diffusion"} else "a100_80|h100"                             # never a job that could not work on anything
    for _ in range(max(0, want - have)):
        if kinds == {"reservoir"}: how = [f"--time={LONG}", f"--time-min={LONG}"]
        elif len(queue("-n", "kf162_work", "-q", "private", "-o", "%A")) < PRIVATE: how = ["-p", "general", "-q", "private", "--time=1440", "--time-min=75"]
        elif [x for x in queue("-n", "kf162_work", "-t", "PD", "-o", "%l") if x == "4:00:00"]: how = [f"--time={SHORT}", "--time-min=75"]
        else: how = [f"--time={LONG}", f"--time-min={LONG}"]                                           # one long job always waits in the public queue
        print("new job", subprocess.run(["sbatch", "--parsable", *how, "--gres=gpu:1", f"--constraint={gpus}", "--export=ALL,DO=work", "../sol_162/job162.sbatch"], capture_output=True, text=True, check=True).stdout.strip(), *how, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("SAVE_EVERY", "1000")                                                   # a checkpoint every 4 to 7 minutes, so that a job can use its time to the end
    os.makedirs(LOCKS, exist_ok=True); leaving = 1; time.sleep(15); small = small_gpu(); print("GPU below 70 GB" if small else "large GPU", flush=True); more_jobs(0)                                             # also replaces cancelled jobs
    try:
        while left() > 1500:
            t = claim(small)
            if t is None: print("no free network left", flush=True); break
            print(f"--- {name(t)}, sampling {t[4]}, {left() / 60:.0f} minutes left", flush=True)
            try: finished = work(t)
            except RuntimeError as e:
                with open(f"{ROOT}/failed.txt", "a") as f: f.write(f"{name(t)} job {JOB}: {e}\n")
                if sum(l.startswith(name(t) + " ") for l in open(f"{ROOT}/failed.txt")) >= 3: leaving = None; raise SystemExit(f"STOP: {name(t)} failed three times")
                raise
            finally: release(t)
            if not finished: break
            more_jobs(0)
    finally:
        if leaving: more_jobs(1)
