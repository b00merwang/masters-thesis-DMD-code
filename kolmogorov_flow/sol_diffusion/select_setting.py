"""Pick the hold-out winner from sel_*.json files (Code 150's rule) and say whether a grid extension is needed."""
import glob, json, sys

res, tags = {}, {}
for f in glob.glob("sel_lr*_s*.json"):
    r = json.load(open(f)); tag = f.split("_lr")[1].split("_s")[0]; lr = float(tag); st = int(f.split("_s")[-1].split(".json")[0])
    res[(lr, st)] = r["Qrms"]["20"]; tags[lr] = tag
if not res:
    sys.exit("no sel_*.json files")
lrs, sts = sorted({k[0] for k in res}), sorted({k[1] for k in res})
for lr in lrs:
    print(f"lr {lr:g}: " + "  ".join(f"steps {st}: {res.get((lr, st), float('nan')):.4f}" for st in sts))
(lb, sb), qb = min(res.items(), key=lambda kv: kv[1])
print(f"best: lr {lb:g}, sampling steps {sb}, hold-out Q20 {qb:.4f}")
if lb == lrs[0]: print(f"lr at the low end: train lr {lb / 2:g} and score it (at most two extensions)")
if lb == lrs[-1]: print(f"lr at the high end: train lr {lb * 2:g} and score it (at most two extensions)")
if sb == sts[0] and sb > 10: print(f"sampling steps at the low end: score steps {max(10, sb // 2)}")
if sb == sts[-1]: print(f"sampling steps at the high end: score steps {sb * 2}")
json.dump({"lr": lb, "lr_tag": tags[lb], "steps": sb, "Q20": qb}, open("choice.json", "w"))
