#!/usr/bin/env python3
"""Code 160b: compute used by the final models of Code 157, from Slurm's accounting and the logs of sol_pool
(protocols/PROTOCOL_160_efficiency_all_models.md). It reads times only, no result of any model. Run on the login node, again when
everything has ended. Python 3.6, standard library only.
Usage: python3 compute160.py [output.json]

Two kinds of records:
  job    a Slurm job with its own program (sacct). If the job went on with work from the list, only the time until "its own program
         has ended" counts for it.
  piece  one stretch of work from the list (worker logs), from "starts" to "ended" or "stopped".
Classes:
  tuning  every setting that was tried, rule stages included; seed 1 of the chosen setting is one of them
  final   the other seeds of the chosen setting, final refits, and scores of finished models
  lost    jobs and pieces that failed, were cancelled or hit their time limit without a checkpoint
Early test forecasts and Code 160's own runs are not part of a model's fit and are listed as "test"; dry runs as "dry"."""
import collections
import glob
import json
import os
import re
import subprocess
import sys
import time

POOL = os.environ.get("POOL", "/scratch/bhwang10/k154/pool"); SINCE = "2026-12-22"
MODELS = [(r"^kf157a", "EDMD and two-scale"), (r"^kf157b", "FNO-64"), (r"^kf157c", "reservoir"), (r"^kf157d", "diffusion"), (r"^kf157f", "FNO-128"),
          (r"^kf157g", "FNO-128 two saves"), (r"^kf157h", "U-Net"), (r"^kf159_?a", "local EDMD"), (r"^kf159_?b", "local EDMD carried")]
DRY = r"dry|smoke|bench|check|gputest|env_rtx|_m[246]_|lr1\.6e-3|_(25|50)k|_(50|25)000_|^kf159_[ab]-(64|128|256|2|3|5)-.*dry"
FINAL = {"FNO-64": None, "FNO-128": r"m32_w64_p32_s[2-5]", "FNO-128 two saves": r"m32_w64_p32_s[2-5]", "U-Net": r"lr4e-4_200(000|k)_s[2-5]|_final", "diffusion": r"lr2e-4_200(000|k)_s[2-5]",
         "local EDMD": r"4096-2-1-0\.5-1-64_s[2-5]|_final", "local EDMD carried": r"_final", "reservoir": r"_final", "EDMD and two-scale": r"_refit"}
# seeds 2-5 of FNO-64 with 32 passes were started before 16 passes won and then stopped: tuning
FINAL["FNO-64"] = r"m28_w96_p16_s[2-5]"


def run(*command):
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.decode()


def seconds(text):
    """the time of a log line such as 'Dec 24 09:27:23 PM'"""
    return time.mktime(time.strptime(SINCE[:4] + " " + text, "%Y %b %d %I:%M:%S %p"))


def gpu_types():
    """node -> type of its GPUs, from the node's features"""
    out = {}
    for line in run("sinfo", "-h", "-N", "-o", "%N %f").splitlines():
        node, features = line.split(None, 1)
        for tag, name in (("a100_80", "A100 80 GB"), ("a100_40", "A100 40 GB"), ("h100", "H100"), ("rtxpro6000", "RTX PRO 6000"), ("l40s", "L40S"), ("a30", "A30"), ("h200", "H200")):
            if tag in features.split(","): out[node] = name; break
    return out


def classify(name, good):
    if re.search(r"^kf157d_(test|export)|^kf160|^kf157e", name): return "test"
    if re.search(DRY, name): return "dry"
    if not good: return "lost"
    model = next((m for p, m in MODELS if re.search(p, name)), None)
    return "final" if model and re.search(FINAL[model], name) else "tuning"


def main():
    types, own_end, records, now = gpu_types(), {}, [], time.time()
    slurm = {}
    for line in run("sacct", "-u", os.environ["USER"], "-S", SINCE, "-n", "-X", "-P", "--format=JobID,JobName%80,State,ElapsedRaw,NCPUS,AllocTRES%120,NodeList,Start").splitlines():
        j, name, state, elapsed, cores, tres, node, start = line.split("|")
        if int(elapsed or 0) == 0: continue
        slurm[j] = dict(name=name, state=state.split()[0], seconds=int(elapsed), cores=int(cores), gpus=int((re.search(r"gres/gpu=(\d+)", tres) or [0, 0])[1]), node=node, start=time.mktime(time.strptime(start, "%Y-%m-%dT%H:%M:%S")))
    line_of = re.compile(r"^(\w{3} \d+ [\d:]+ [AP]M) worker (\d+): (.*)$"); unfinished = 0
    for file in glob.glob(POOL + "/log/worker_*.log"):
        open_piece = None
        for line in open(file, errors="replace"):
            m = line_of.match(line)
            if not m: continue
            t, job, text = seconds(m.group(1)), m.group(2), m.group(3); s = slurm.get(job)
            if text == "its own program has ended": own_end[job] = t; continue
            a = re.match(r"starts (\d+) (\S+) ", text); b = re.match(r"(\d+) (\S+) (ended with code (\d+)|stopped at the time limit)", text)
            if a: open_piece = (a.group(2), t)
            elif b and open_piece:
                good = b.group(4) in (None, "0"); records.append(("piece", open_piece[0], t - open_piece[1], job, good)); open_piece = None
        if open_piece and s:                                                     # still running, or the job was cut off in the middle
            end = now if s["state"] == "RUNNING" else s["start"] + s["seconds"]; unfinished += s["state"] == "RUNNING"
            records.append(("piece", open_piece[0], max(0, end - open_piece[1]), job, True))
    for j, s in slurm.items():
        if re.match(r"kfpool", s["name"]) or not re.match(r"kf15[79]", s["name"]): continue
        t = own_end[j] - s["start"] if j in own_end else s["seconds"]; good = j in own_end or s["state"] in ("COMPLETED", "RUNNING")
        if s["state"] == "RUNNING" and j not in own_end: unfinished += 1
        records.append(("job", s["name"], t, j, good))
    total = collections.defaultdict(lambda: collections.defaultdict(float)); names = collections.defaultdict(set)
    for kind, name, t, job, good in records:
        s = slurm.get(job)
        if s is None: print("no accounting for job", job, name); continue
        model = next((m for p, m in MODELS if re.search(p, name)), "other"); c = classify(name, good); row = total[model, c]
        unit = "GPU-h " + types.get(s["node"], s["node"]) if s["gpus"] else "CPU core-h"
        row[unit] += t / 3600 * (s["gpus"] if s["gpus"] else s["cores"]); row["records"] += 1; names[model, c].add(name)
    units = sorted({u for r in total.values() for u in r if u != "records"})
    print(f"{'model':22s}{'class':8s}{'records':>8s}" + "".join(f"{u:>20s}" for u in units))
    for (model, c), r in sorted(total.items()): print(f"{model:22s}{c:8s}{int(r['records']):8d}" + "".join(f"{r[u]:20.1f}" if u in r else f"{'-':>20s}" for u in units))
    # check: the pieces of a job, its own program and its idle time together may not be longer than the job
    used = collections.defaultdict(float)
    for kind, name, t, job, good in records: used[job] += t
    over = [(j, used[j], slurm[j]["seconds"]) for j in used if j in slurm and used[j] > slurm[j]["seconds"] + 120 and slurm[j]["state"] != "RUNNING"]
    held = sum(s["seconds"] * s["gpus"] for s in slurm.values() if re.match(r"kf(pool|15[79])", s["name"])); worked = sum(t * slurm[j]["gpus"] for _, _, t, j, _ in records if j in slurm)
    print(f"{len(records)} records, {unfinished} still running; jobs whose records are longer than the job: {over}; GPU-hours held {held / 3600:.1f}, in these records {worked / 3600:.1f}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(dict(made=time.strftime("%Y-%m-%d %I:%M %p"), still_running=unfinished, rows=[dict(model=m, kind=c, names=sorted(names[m, c]), **r) for (m, c), r in sorted(total.items())]), f, indent=1)


if __name__ == "__main__":
    main()
