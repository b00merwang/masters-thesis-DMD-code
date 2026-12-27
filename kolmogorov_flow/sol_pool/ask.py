#!/usr/bin/env python3
"""Prints how many new GPU workers to request now (short_workers.sh). Python 3.6, standard library only.
Wanted: one worker for every piece of work that could start now, and one for every piece whose GPU has less than SOON minutes left;
minus the requests already waiting and the workers without work. Never more than WAIT requests at a time."""
import os
import re
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import pool

WAIT, SOON = 6, 15


def types(need):
    """constraint for Slurm: only GPUs that can do the work that needs one (BY_GPU in pool.py)"""
    if any(re.search(pool.PYTORCH, j["name"]) for j in need):
        return "a100_80|a100_40|h100|rtxpro6000"
    if any(j["gpus"] and not re.search(r"^kf157[bfg]_m.*_s[2-5]$", j["name"]) for j in need):   # the first network of a setting
        return "a100_80"
    return "a100_80|a100_40|h100"


def count(jobs, workers):
    """workers: {number: (state, minutes left)}"""
    busy = {j["worker"]: j for j in jobs.values() if j["state"] == "RUNNING"}
    now = [j for j in jobs.values() if j["state"] == "WAITING" and pool.ready(j, jobs, set()) is True]   # also rule stages without a GPU
    soon = [j for j in busy.values() if j["gpus"] and j["worker"] in workers and workers[j["worker"]][1] < SOON]
    pending = sum(s == "PD" for s, _ in workers.values())
    idle = sum(s != "PD" and n not in busy and left > 60 for n, (s, left) in workers.items())
    want = min(len(now) + len(soon) - pending - (0 if now else idle), WAIT - pending)   # work that waits beside an idle worker needs another type of GPU
    return max(want, 0), types(now + soon), "%d pieces ready, %d on a GPU with less than %d minutes, %d requests waiting, %d idle workers" % (len(now), len(soon), SOON, pending, idle)


if __name__ == "__main__":
    text = subprocess.run([pool.SQUEUE, "-u", os.environ["USER"], "-h", "-n", "kfpool,kfpool4h", "-t", "PD,CF,R", "-o", "%i|%t|%L"],
                          stdout=subprocess.PIPE, check=True).stdout.decode()
    rows = [r.split("|") for r in text.split()]
    jobs = pool.load()
    workers = {i: (s, 0 if s == "PD" else pool.minutes(left)) for i, s, left in rows}
    for j in jobs.values():
        j["worker"] = str(j["worker"]) if j["worker"] else None
    number, gpus, why = count(jobs, workers)
    print(number, gpus); print(why, file=sys.stderr)
