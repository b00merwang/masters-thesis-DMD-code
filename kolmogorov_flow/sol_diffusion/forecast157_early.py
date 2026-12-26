"""The diffusion model's test forecasts, made before the other models of Code 157 are finished and without showing any error (step added on
December 26, see PROTOCOL_157_head_to_head.md). Runs forecast157.py unchanged through forecast157_resume.py, but every number that compares a
forecast with the truth (Q, err_mean) is removed before anything is written or printed. The result is called scores_hidden.json, so the common
test cannot read it. Once every model is frozen, unseal157.py computes the errors from the saved forecasts and writes scores.json.
Usage: the same as forecast157.py."""
import json, os, shutil
import forecast157
import forecast157_resume as resume

HIDDEN = ("Q", "err_mean")


class NoErrors:
    """takes the place of the module json inside forecast157.py"""
    @staticmethod
    def dump(res, f):
        json.dump({k: v for k, v in res.items() if k not in HIDDEN}, f); f.close()

    @staticmethod
    def dumps(_):
        return "forecasts saved; errors not shown before every model is frozen"


if __name__ == "__main__":
    out = resume.args[resume.args.index("--out") + 1]
    if os.path.exists(os.path.join(out, "scores_hidden.json")):
        raise SystemExit(f"{out} is already finished")
    resume.check_job()
    print(f"{len([f for f in os.listdir(resume.saved) if f.endswith('.pt')])} saved results in {resume.saved}", flush=True)
    forecast157.EDM.sample = resume.sample
    forecast157.json = NoErrors
    forecast157.main()
    os.replace(os.path.join(out, "scores.json"), os.path.join(out, "scores_hidden.json"))
    print(f"sampling time over all parts: {resume.seconds:.0f} s")
    shutil.rmtree(resume.saved)
