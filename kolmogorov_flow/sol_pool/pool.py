#!/usr/bin/env python3
"""A list of waiting work for our own running jobs on Sol. A job that has finished its own program goes on with the next piece
of work from this list until its time limit (worker.sh), instead of giving its GPU back and queueing again.
sbatch.sh and squeue.sh stand in for Slurm's commands inside a worker (as $POOL/bin/sbatch and squeue), so the choose*.sbatch
chains work unchanged: what they submit lands in this list. One JSON file, one script copy and one file of variables per piece of work in $POOL/jobs.
Python 3.6, standard library only.
    pool.py submit <sbatch arguments>    add work, print its number (below 1,000,000; Slurm's own numbers are above)
    pool.py next <worker> <cores> <GB> <GPUs> <minutes left>    take the first piece that fits, print its number
    pool.py better <worker> <cores> <GB> <GPUs> <minutes left>  a piece that should replace this worker's early test forecast, if any
    pool.py show <number>                its settings as shell variables, for worker.sh
    pool.py end <number> <exit code>     mark it as ended
    pool.py requeue <number>             put interrupted work back (its code resumes from a checkpoint)
    pool.py find <name>                  number of the waiting or running piece with this name
    pool.py list                         table of everything"""
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time

POOL = os.environ.get("POOL", "/scratch/bhwang10/k154/pool")
SQUEUE = os.environ.get("REAL_SQUEUE", "/packages/apps/slurm-x86_64/current/bin/squeue")
JOBS, LOCK = os.path.join(POOL, "jobs"), os.path.join(POOL, "lock")
ONLY = os.environ.get("POOL_ONLY", "")                  # set by worker.sbatch: a worker with another type of GPU takes only some work
# What a type of GPU may take. Looked up here at every request, because Slurm keeps the copy of worker.sbatch from the time a job was
# submitted, so the pattern in ONLY of a job that waited for long can be out of date.
# The FNOs and the local EDMDs compute in double precision, for which an RTX PRO 6000 has a fifth of the speed of an A100.
PYTORCH = r"^kf157(h_lr|d_train|d_test)"
BY_GPU = [("80GB", ""),                                  # the A100 80 GB: everything, also if ONLY was inherited from another worker
          ("H100", PYTORCH + r"|^kf157(b_m24_|[bfg]_m.*_s[2-5]$)|^kf159_a-4096-.*_s[2-5]$"),
          ("40GB", PYTORCH + r"|^kf157[bfg]_m.*_s[2-5]$"),    # the FNOs need up to 30 GB
          ("", PYTORCH)]
STALE = 900                                             # a worker without a sign of life for this many seconds is gone

# name pattern, order (lowest first), minutes that must be left to start it (None: its own time limit), resumes after a stop
KINDS = [(r"^kf157[bh]_choose", 0, 20, False),        # measured: 3 minutes
         (r"^kf157b_m28_w96_p32_s[2-5]$", 9, 10**6, True), # not needed: 16 passes beat 32 for seed 1 (December 27)
         (r"choose", 0, 45, False),
         (r"^kf157d_export", 0, 45, False),              # reads runs 35 and 36 for the diffusion model
         (r"^kf157e_(score_go|unseal)", 0, 10, False),            # hands the scores of the common test to Slurm (needs 128 GB)
         (r"^kf157h_final", 0, 30, False),
         (r"^kf159[ab]_final", 0, 25, False),            # scores of finished models: minutes
         (r"^kf157h_lr4e-4_200000_s[2-5]", 7.5, 60, True), # started ahead of the rule: only on GPUs with nothing else to do
         (r"^kf157h_lr.*_200000_", 1, 60, True),        # the longest chain of all: four more networks follow
         (r"^kf157[bfg]_m\d+_w\d+_p64_s1$", 2, 25, True), # takes minutes: 64 passes are over the 24-hour cap
         (r"^kf159_a-8192-", 5, 330, True),             # about 4 hours per pass, saved after every pass
         (r"^kf159_a-4096-", 3, 60, True),              # 45 minutes per pass, saved after every pass
         (r"^kf159_a-2048-", 3, 80, False),             # measured: 54 minutes
         (r"^kf159_b-16-", 3, 220, True),               # 2.8 hours per pass, saved after every pass
         (r"^kf159_b-24-", 3, 330, True),               # its second pass is probably over the 24-hour cap, which the fit checks itself
         (r"^kf159_", 3, None, False),
         (r"^kf157h_lr", 4, 60, True),
         (r"^kf157[bfg]_m.*_s1$", 5, 60, True),          # the FNO rules wait for these
         (r"^kf157d_test_check", 0.5, 45, False),       # check of the early test forecasts
         (r"^kf157d_test", 9, 30, True),                 # early test forecasts, about 12 hours each, every result saved: only on GPUs that nothing else needs
         (r"^kf157d_train", 6, 60, True),
         (r"^kf157[bfg]_m\d", 7, 30, True),              # more seeds of an FNO
         (r"^kf157c_final_1\d{5}_", 8, 540, False),
         (r"^kf157c_final_[5-9]\d{4}_", 8, 240, False),
         (r"^kf157a_refit", 8, 1200, False)]
MEASURED_GB = [(r"^kf157[fg]_m\d", 60)]                 # asks for 96 GB, but its measured peak is 22 GB
KEEP = re.compile(r"^(C15\d_\w+|DRY|FINAL|RUN|RUNS|LR|STEPS|SEED|TAG|K|ST|NAME|ARGS|OUT|CMD|KIND|STAGES)$")   # passed on by --export=ALL


def kind(job):
    for pattern, order, minutes, resumes in KINDS:
        if re.search(pattern, job["name"]):
            return order, 1 if os.environ.get("POOL_TEST") else (job["limit"] if minutes is None else minutes), resumes
    return 9, job["limit"], False


def allowed():
    """name pattern of the GPU work this worker may take"""
    if not ONLY or os.environ.get("POOL_TEST"):
        return ONLY
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], stdout=subprocess.PIPE, timeout=60).stdout.decode()
    except (OSError, subprocess.TimeoutExpired):
        return ONLY
    return next(pattern for name, pattern in BY_GPU if name in gpu) if gpu.strip() else ONLY


def memory(job):
    return min([gb for pattern, gb in MEASURED_GB if re.search(pattern, job["name"])] + [job["gb"]])


class Lock:
    """only one process at a time reads and changes the list (mkdir is atomic on the shared disk)"""
    def __enter__(self):
        start = time.time()
        while True:
            try:
                return os.mkdir(LOCK)
            except FileExistsError:
                try:
                    if time.time() - os.stat(LOCK).st_mtime > 120:                              # left behind by a killed process
                        os.rename(LOCK, "%s_old_%d_%d" % (LOCK, os.getpid(), time.time()))
                except FileNotFoundError:
                    pass
                if time.time() - start > 600:
                    sys.exit("pool: could not get the lock in 10 minutes")
                time.sleep(0.2 + 0.3 * random.random())

    def __exit__(self, *_):
        os.rmdir(LOCK)


def path(number, end=".json"):
    return os.path.join(JOBS, str(number) + end)


def load():
    out = {}
    for f in os.listdir(JOBS):
        if f.endswith(".json"):
            with open(os.path.join(JOBS, f)) as h:
                job = json.load(h)
            out[job["id"]] = job
    return out


def save(job):
    tmp = path(job["id"], ".tmp")
    with open(tmp, "w") as h:
        json.dump(job, h, indent=1)
    os.replace(tmp, path(job["id"]))


def minutes(text):
    """Slurm's time formats: minutes, H:MM:SS, D-HH:MM:SS"""
    days, _, rest = text.rpartition("-")
    p = [int(x) for x in rest.split(":")]
    if days:
        p += [0] * (3 - len(p))
    elif len(p) == 1:
        return p[0]
    elif len(p) == 2:
        p = [0] + p
    return int(days or 0) * 1440 + p[0] * 60 + p[1] + (p[2] > 0)


def gigabytes(text):
    m = re.match(r"^(\d+)([GM]?)$", text)
    return int(m.group(1)) / (1 if m.group(2) == "G" else 1024)


def options(argv):
    """sbatch options as a dictionary, the script and its arguments"""
    short = {"-J": "job-name", "-c": "cpus-per-task", "-t": "time", "-o": "output", "-p": "partition", "-q": "qos"}
    known = set(short.values()) | {"mem", "gres", "dependency", "export"}
    opt, i = {}, 0
    while i < len(argv) and argv[i].startswith("-"):
        a = argv[i]
        if a == "--parsable":
            opt["parsable"] = True
        elif a in short:
            i += 1; opt[short[a]] = argv[i]
        else:
            key, eq, value = a[2:].partition("=")
            if not a.startswith("--") or key not in known:
                sys.exit("pool: sbatch option %s is not supported" % a)
            if not eq:
                i += 1; value = argv[i]
            opt[key] = value
        i += 1
    return opt, argv[i:]


def submit(argv):
    opt, rest = options(argv)
    script = os.path.abspath(rest[0])
    head = {}
    with open(script) as h:
        for line in h:
            if line.startswith("#SBATCH"):
                head.update(options(shlex.split(line[7:], comments=True))[0])
    o = dict(head, **opt)
    names = [x for x in o.get("export", "ALL").split(",") if x]
    env = {k: v for k, v in os.environ.items() if KEEP.match(k)} if "ALL" in names else {}
    env.update(x.split("=", 1) for x in names if "=" in x)
    after = [(d.split(":")[0], [int(x) for x in d.split(":")[1:]]) for d in o.get("dependency", "").split(",") if d]
    if any(t not in ("afterany", "afterok") for t, _ in after):
        sys.exit("pool: dependency %s is not supported" % o["dependency"])
    job = dict(name=o.get("job-name", os.path.basename(script)), script=script, args=rest[1:], cwd=os.getcwd(), after=after,
               cores=int(o.get("cpus-per-task", 1)), gb=gigabytes(o.get("mem", "4G")), gpus=0 if o.get("gres", "none") == "none" else 1,
               limit=minutes(o.get("time", "60")), state="WAITING", worker=None, runs=0, code=None, submitted=time.time())
    with Lock():
        job["id"] = max([10000] + list(load())) + 1
        out = o.get("output", "pool_%x_%j.out").replace("%x", job["name"]).replace("%j", str(job["id"]))
        job["log"] = os.path.join(job["cwd"], out)
        shutil.copyfile(script, path(job["id"], ".sh"))
        with open(path(job["id"], ".env"), "w") as h:
            h.writelines("export %s=%s\n" % (k, shlex.quote(v)) for k, v in sorted(env.items()))
        save(job)
    print(job["id"] if o.get("parsable") else "Submitted batch job %d" % job["id"])


def slurm_ended(numbers):
    """of these Slurm jobs, the ones whose own program has ended (noted by their worker) or that have left the queue"""
    ended = {n for n in numbers if os.path.exists(os.path.join(POOL, "main_ended", str(n)))}
    for n in numbers - ended:
        r = subprocess.run([SQUEUE, "-h", "-j", str(n), "-o", "%T"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        text, err = r.stdout.decode().strip(), r.stderr.decode()
        if (r.returncode == 0 and not text) or "Invalid job id" in err:
            ended.add(n)
    return ended


def ready(job, jobs, slurm):
    """True: may start; False: wait; None: it can never start (afterok on work that failed)"""
    for how, numbers in job["after"]:
        for n in numbers:
            if n >= 1000000:
                if n not in slurm:
                    return False
            elif n in jobs and jobs[n]["state"] != "ENDED":
                return False
            elif how == "afterok" and (n not in jobs or jobs[n]["code"] != 0):
                return None
    return True


def take(worker, cores, gb, gpus, left):
    cores, gb, gpus, left = int(cores), float(gb), int(gpus), int(left)
    only = allowed()
    waiting = [j for j in load().values() if j["state"] == "WAITING"]
    slurm = slurm_ended({n for j in waiting for _, ns in j["after"] for n in ns if n >= 1000000})
    with Lock():
        jobs = load()
        for j in jobs.values():                                                 # work of a worker that has disappeared
            if j["state"] == "RUNNING":
                try:
                    age = time.time() - os.stat(os.path.join(POOL, "beat", str(j["worker"]))).st_mtime
                except FileNotFoundError:
                    age = STALE + 1
                if age > STALE:
                    j.update(dict(state="WAITING", worker=None) if kind(j)[2] else dict(state="ENDED", code=255)); save(j)
        if sum(worker in j.get("failed_on", []) for j in jobs.values()) >= 2:   # its node or GPU does not work: nothing more for it
            return
        double = gpus and (not only or "kf159" in only) and not os.environ.get("POOL_TEST")   # an A100 80 GB or H100: first what no other GPU can do
        for j in sorted(jobs.values(), key=lambda j: (kind(j)[0] + 10 * bool(double and re.search(PYTORCH, j["name"])), j["id"])):
            if j["state"] != "WAITING" or (j["gpus"] and not re.search(only, j["name"])) or worker in j.get("failed_on", []):
                continue
            ok = ready(j, jobs, slurm)
            if ok is None:
                j.update(state="ENDED", code=254); save(j); continue
            if not ok or j["cores"] > cores or memory(j) > gb or j["gpus"] > gpus or kind(j)[1] > left:
                continue
            if gpus and not j["gpus"] and kind(j)[0] > 0:                       # a GPU is lent to work without a GPU only for the short rule stages
                continue
            j.update(state="RUNNING", worker=worker, runs=j["runs"] + 1, started=time.time()); save(j)
            return print(j["id"])


def better(worker, cores, gb, gpus, left):
    """number of a waiting piece that this worker could start now and that comes before an early test forecast (order 9); changes nothing"""
    cores, gb, gpus, left = int(cores), float(gb), int(gpus), int(left)
    only, jobs = allowed(), load()
    for j in sorted(jobs.values(), key=lambda j: (kind(j)[0], j["id"])):
        if (j["state"] == "WAITING" and kind(j)[0] < 9 and (not j["gpus"] or re.search(only, j["name"])) and worker not in j.get("failed_on", []) and j["cores"] <= cores
                and memory(j) <= gb and j["gpus"] <= gpus and kind(j)[1] <= left and (j["gpus"] or not gpus or kind(j)[0] <= 0) and ready(j, jobs, set())):
            return print(j["id"])


def request():
    """every few minutes: requests new GPUs if work needs them soon (short_workers.sh); a failure here never disturbs a worker"""
    try:
        if os.environ.get("POOL_TEST") or not os.environ.get("SLURM_JOB_ID"):
            return
        window = int(time.time() // 240)
        try:
            os.mkdir(os.path.join(POOL, "asked", str(window)))                     # atomic on the shared disk: one worker per 4 minutes
        except FileExistsError:
            return
        for old in os.listdir(os.path.join(POOL, "asked")):
            if int(old) < window - 5:
                os.rmdir(os.path.join(POOL, "asked", old))
        with open(os.path.join(POOL, "log", "requests.log"), "a") as log:
            log.write(time.strftime("%b %d %I:%M:%S %p\n")); log.flush()
            subprocess.Popen(["bash", os.path.join(os.path.dirname(os.path.realpath(__file__)), "short_workers.sh"), "6"],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    except Exception:
        pass


def change(number, **new):
    with Lock():
        with open(path(number)) as h:
            job = json.load(h)
        job.update(new); save(job)


def finish(number, code):
    """end of a piece of work; if work on a GPU fails within 10 minutes, the GPU may be the reason: 3 other workers may try it"""
    with Lock():
        with open(path(number)) as h:
            job = json.load(h)
        now = time.time(); failed_on = job.get("failed_on", [])
        if code and job["gpus"] and now - job["started"] < 600:
            failed_on = failed_on + [job["worker"]]
        again = len(failed_on) > len(job.get("failed_on", [])) and len(failed_on) < 4
        job.update(failed_on=failed_on, code=code, ended=now, state="WAITING" if again else "ENDED", worker=None if again else job["worker"]); save(job)


def show(number):
    with open(path(number)) as h:
        j = json.load(h)
    for k, v in (("NAME", j["name"]), ("CWD", j["cwd"]), ("LOG", j["log"]), ("CORES", j["cores"]), ("RESUMES", int(kind(j)[2]))):
        print("W_%s=%s" % (k, shlex.quote(str(v))))
    print("W_ARGS=(%s)" % " ".join(shlex.quote(a) for a in j["args"]))


def find(name):
    for j in load().values():
        if j["name"] == name and j["state"] != "ENDED":
            return print(j["id"])


def table():
    jobs = load(); clock = lambda t: time.strftime("%b %d %I:%M %p", time.localtime(t)) if t else "-"
    for j in sorted(jobs.values(), key=lambda j: ({"RUNNING": 0, "WAITING": 1, "HELD": 1, "ENDED": 2}[j["state"]], kind(j)[0], j["id"])):
        after = ",".join(str(n) for _, ns in j["after"] for n in ns if n >= 1000000 or (n in jobs and jobs[n]["state"] != "ENDED"))
        print("%6d %-8s %-36s worker %-8s run %d started %-15s code %-4s %s" % (j["id"], j["state"], j["name"], j["worker"] or "-", j["runs"],
              clock(j.get("started")), "-" if j["code"] is None else j["code"], "after " + after if after and j["state"] == "WAITING" else ""))


if __name__ == "__main__":
    for d in ("jobs", "beat", "main_ended", "log", "bin", "asked"):
        os.makedirs(os.path.join(POOL, d), exist_ok=True)
    for name in ("sbatch", "squeue"):
        if not os.path.exists(os.path.join(POOL, "bin", name)):
            try:
                os.symlink(os.path.join(os.path.dirname(os.path.realpath(__file__)), name + ".sh"), os.path.join(POOL, "bin", name))
            except FileExistsError:
                pass
    command, rest = (sys.argv[1:2] or ["help"])[0], sys.argv[2:]
    if command == "submit": submit(rest)
    elif command == "next": take(*rest); request()
    elif command == "better": better(*rest); request()
    elif command == "show": show(int(rest[0]))
    elif command == "end": finish(int(rest[0]), int(rest[1]))
    elif command == "requeue": change(int(rest[0]), state="WAITING", worker=None); request()
    elif command == "hold": change(int(rest[0]), state="HELD")            # nobody takes it until "requeue"
    elif command == "find": find(rest[0])
    elif command == "list": table()
    else: print(__doc__)
