#!/bin/bash
#SBATCH -J kf157h_test
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-02:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157h_%x_%j.out
# Mean forecast of the 5 chosen networks of Code 157h. FINAL=1, RUN="8 9": hold-out score (submitted by choose157h.sbatch).
# RUN=35 or 36: the test for Code 157e (submitted by submit157e.sh), only once everything is frozen; the free run is made on the
# first run only. DRY=1: tiny networks, and runs 8 and 9 in place of the test runs.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh; set -e
D=runs157h; T=kf128_test3536.h5; O=test157h; X=""; FIRST=35
if [ "$DRY" = 1 ]; then D=runs157h_dry; T=kf128_test3536_dry.h5; O=test157h_dry; X=--dry; FIRST=8; fi
if [ "$FINAL" = 1 ]; then T=kf128_trainval.h5; O=$D/final; X="$X --scores_only"; elif [ "$DRY" != 1 ]; then test -f /scratch/bhwang10/k154/drive_mirror/long_157/frozen_157.txt; fi
for R in $RUN; do
  F=""; if [ "$FINAL" != 1 ] && [ $R = $FIRST ]; then F=--free_run; fi
  python forecast157h.py --choice $D/choice157h.json --data $T --run $R --out $O/run$R $X $F
done
if [ "$FINAL" != 1 ]; then exit 0; fi
python - $O <<'PY'
import json, math, sys
d = [json.load(open(f"{sys.argv[1]}/run{r}/scores.json")) for r in (8, 9)]
rms = lambda k, h: math.sqrt(sum(x * x for s in d for x in s[k][h]) / sum(len(s[k][h]) for s in d))
for k, name in (("Q", "mean of the 5 forecasts"), ("Q_single", "one network")): print(f"hold-out runs 8+9, {name}:", " ".join(f"Q{h} {rms(k, h):.4f}" for h in d[0][k]))
PY
