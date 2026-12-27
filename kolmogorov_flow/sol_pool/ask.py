#!/usr/bin/env python3
"""Prints how many new GPU workers to request now (short_workers.sh). Python 3.6, standard library only.
Wanted: one worker for every piece of work that could start now, and one for every piece whose GPU has less than SOON minutes left
(SLOW minutes while a request has waited for more than 5 minutes);
minus the requests already waiting and the workers without work. Never more than WAIT requests at a time."""
import os
import re
import subprocess
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import pool

WAIT, SOON, SLOW = 6, 11, 120   # work stops 6 minutes before the end and an idle worker leaves after 5, so 11 at most


def types(need):
    """constraint for Slurm: only GPUs that can do the work that needs one (BY_GPU in pool.py)"""
    if any(re.search(pool.PYTORCH, j["name"]) for j in need) or not any(j["gpus"] for j in need):
        return "a100_80|a100_40|h100|rtxpro6000"
    if any(j["gpus"] and not re.search(r"^kf157[bfg]_m.*_s[2-5]$", j["name"]) for j in need):   # the first network of a setting
        return "a100_80"
    return "a100_80|a100_40|h100"


def count(jobs, workers, SOON=SOON, slurm=frozenset()):
    """workers: {number: (state, minutes left)}"""
    busy = {j["worker"]: j for j in jobs.values() if j["state"] == "RUNNING"}
    now = [j for j in jobs.values() if j["state"] == "WAITING" and pool.ready(j, jobs, slurm) is True]   # also rule stages without a GPU
    soon = [j for j in busy.values() if j["gpus"] and j["worker"] in workers and workers[j["worker"]][1] < SOON]
    pending = sum(s == "PD" for s, _ in workers.values())
    idle = sum(s != "PD" and n not in busy and left > 60 for n, (s, left) in workers.items())
    want = min(len(now) + len(soon) - pending - (0 if now else idle), WAIT - pending)   # work that waits beside an idle worker needs another type of GPU
    return max(want, 0), types(now + soon), "%d pieces ready, %d on a GPU with less than %d minutes, %d requests waiting, %d idle workers" % (len(now), len(soon), SOON, pending, idle)


if __name__ == "__main__":
    text = subprocess.run([pool.SQUEUE, "-u", os.environ["USER"], "-h", "-n", "kfpool,kfpool4h", "-t", "PD,CF,R", "-o", "%i|%t|%L|%V"],
                          stdout=subprocess.PIPE, check=True).stdout.decode()
    rows = [r.split("|") for r in text.split()]
    jobs = pool.load()
    workers = {i: (s, 0 if s == "PD" else pool.minutes(left)) for i, s, left, _ in rows}
    for j in jobs.values():
        j["worker"] = str(j["worker"]) if j["worker"] else None
    # a request that has waited for 5 minutes: the queue is slow, so ask much earlier
    slow = any(s == "PD" and time.time() - time.mktime(time.strptime(t, "%Y-%m-%dT%H:%M:%S")) > 300 for _, s, _, t in rows)
    number, gpus, why = count(jobs, workers, SLOW if slow else SOON,
                              pool.slurm_ended({n for j in jobs.values() if j["state"] == "WAITING" for _, ns in j["after"] for n in ns if n >= 1000000}))
    print(number, gpus); print(why, file=sys.stderr)
