"""Runs forecast157.py unchanged, but in a form that can be stopped and started again. The diffusion model's test forecasts take
up to a day per network and run; this way they can use what is left of any of our jobs, and a job that is cut off loses minutes
instead of a day. Every result of the sampler is saved together with the state of the random number generator. A restarted job
goes through forecast157.py again, takes the saved results in place of computing them, and continues with the same random
numbers, so the forecasts do not depend on how often the job was stopped. The saved results are deleted at the end.
Usage: the same as forecast157.py."""
import hashlib, json, os, shutil, sys, time
import torch
import forecast157
from model import EDM

args = sys.argv[1:]
saved = args[args.index("--out") + 1] + "_unfinished"
compute = EDM.sample                                    # the sampler itself, model.py
count, seconds = 0, 0.0                                 # sampler calls so far, and their computing time over all parts


def check_job():
    """saved results may only be used by the same command with the same network"""
    with open(args[args.index("--model") + 1], "rb") as f:
        job = {"arguments": args, "network": hashlib.sha256(f.read()).hexdigest()}
    name = os.path.join(saved, "job.json"); os.makedirs(saved, exist_ok=True)
    if not os.path.exists(name):
        with open(name + ".tmp", "w") as f:
            json.dump(job, f)
        os.replace(name + ".tmp", name)
    with open(name) as f:
        if json.load(f) != job:
            sys.exit(f"{saved} belongs to another forecast")


def sample(self, cond, steps, gen):
    """takes the place of EDM.sample: result number `count`, from the disk if it is there, otherwise computed and saved"""
    global count, seconds
    name = os.path.join(saved, f"{count:05d}.pt"); count += 1
    size = cond.double().square().sum().item()          # to recognize that a saved result belongs to these two past saves
    if os.path.exists(name):
        r = torch.load(name, map_location=cond.device)
        if abs(r["size"] - size) > 1e-9 * size:
            sys.exit(f"{name} was computed from other fields")
        gen.set_state(r["random"].cpu())
    else:
        t = time.time(); x = compute(self, cond, steps, gen)
        if x.is_cuda:
            torch.cuda.synchronize()
        r = {"result": x, "random": gen.get_state(), "size": size, "seconds": time.time() - t}
        torch.save(r, name + ".tmp"); os.replace(name + ".tmp", name)
    seconds += r["seconds"]
    return r["result"]


if __name__ == "__main__":
    check_job()
    print(f"{len([f for f in os.listdir(saved) if f.endswith('.pt')])} saved results in {saved}", flush=True)
    EDM.sample = sample
    forecast157.main()
    print(f"sampling time over all parts: {seconds:.0f} s")
    shutil.rmtree(saved)
