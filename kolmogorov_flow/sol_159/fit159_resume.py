"""Runs fit159.py unchanged, but in a form that can be stopped and started again: with 8,192 features a fit takes about a day, more than
any of our GPUs has left. Every fitted pass is saved. A restarted job goes through fit159.py again, takes the finished passes from the
disk in place of fitting them, and fits the next one. All other steps are repeated and give the same numbers, because the noise and the
random features come from fixed seeds. The time of earlier parts counts towards the 24-hour cap. The saved passes are deleted at the
end. Usage: the same as fit159.py."""
import hashlib, json, os, shutil, sys, time
import torch
import fit159
import local_edmd as le

args = sys.argv[1:]
value = lambda name, default: args[args.index(name) + 1] if name in args else default
saved = os.path.join(value("--out", ""), f"{value('--name', '')}_s{value('--seed', '1')}_unfinished")
compute = le.fit_pass                                   # the fit of one pass, local_edmd.py
count, earlier = 0, 0.0                                 # passes so far; seconds that earlier parts of this job spent on them


def fit_pass(p, samples, memory, seconds_left=float("inf")):
    """takes the place of le.fit_pass: pass number `count`, from the disk if it is there, otherwise fitted and saved"""
    global count, earlier
    name = os.path.join(saved, f"{count:02d}.pt"); count += 1
    if os.path.exists(name):
        r = torch.load(name, map_location=le.DEV, weights_only=False)
        if r["a"].shape != (len(p.grid.ring), p.columns):
            sys.exit(f"{name} belongs to another fit")
        p.a, p.error = r["a"], r["error"]; earlier += r["seconds"]
        print(f"pass from {name}, fitted earlier in {r['seconds']:.0f} s", flush=True)
        return r["summary"]
    t = time.time(); summary = compute(p, samples, memory, seconds_left - earlier)
    torch.save(dict(a=p.a, error=p.error, summary=dict(summary), seconds=time.time() - t), name + ".tmp"); os.replace(name + ".tmp", name)
    return summary


if __name__ == "__main__":
    os.makedirs(saved, exist_ok=True); job = os.path.join(saved, "job.json")
    here = dict(arguments=args, code=[hashlib.sha256(open(m.__file__, "rb").read()).hexdigest() for m in (fit159, le)])
    if not os.path.exists(job):
        with open(job, "w") as f: json.dump(here, f)
    if json.load(open(job)) != here:
        sys.exit(f"{saved} belongs to another fit")
    le.fit_pass = fit_pass
    fit159.main()
    shutil.rmtree(saved)
