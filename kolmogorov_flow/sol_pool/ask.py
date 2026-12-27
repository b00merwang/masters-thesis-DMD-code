#!/usr/bin/env python3
"""Prints how many new GPU workers to request now (short_workers.sh). Python 3.6, standard library only.
Wanted: one worker for every piece of work that could start now, and one for every piece whose GPU has less than SOON minutes left;
minus the requests already waiting and the workers without work. Never more than WAIT requests at a time."""
import os
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import pool

WAIT, SOON = 6, 15


def count(jobs, workers):
    """workers: {number: (state, minutes left)}"""
    gpu = [j for j in jobs.values() if j["gpus"]]
    busy = {j["worker"]: j for j in jobs.values() if j["state"] == "RUNNING"}
    now = sum(j["state"] == "WAITING" and pool.ready(j, jobs, set()) is True for j in jobs.values())   # also the rule stages without a GPU, which run in these workers
    soon = sum(j["state"] == "RUNNING" and j["worker"] in workers and workers[j["worker"]][1] < SOON for j in gpu)
    pending = sum(s == "PD" for s, _ in workers.values())
    idle = sum(s != "PD" and n not in busy and left > 60 for n, (s, left) in workers.items())
    want = min(now + soon - pending - (0 if now else idle), WAIT - pending)   # work that waits beside an idle worker needs another type of GPU
    return max(want, 0), "%d pieces ready, %d on a GPU with less than %d minutes, %d requests waiting, %d idle workers" % (now, soon, SOON, pending, idle)


if __name__ == "__main__":
    text = subprocess.run([pool.SQUEUE, "-u", os.environ["USER"], "-h", "-n", "kfpool,kfpool4h", "-t", "PD,CF,R", "-o", "%i|%t|%L"],
                          stdout=subprocess.PIPE, check=True).stdout.decode()
    rows = [r.split("|") for r in text.split()]
    jobs = pool.load()
    workers = {i: (s, 0 if s == "PD" else pool.minutes(left)) for i, s, left in rows}
    for j in jobs.values():
        j["worker"] = str(j["worker"]) if j["worker"] else None
    number, why = count(jobs, workers)
    print(number); print(why, file=sys.stderr)
