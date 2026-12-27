#!/bin/bash
#SBATCH -J kf160_fortran
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 0-02:00:00
#SBATCH -o /scratch/bhwang10/k154/log_160_%x_%j.out
# Code 160e: times the Fortran program that made the data (it uses one core). One 20-save forecast (4 time units, 2,000 steps) from 20 start points
# of hold-out run 8, the ones of Code 160a, after 3 warm-up runs. DRY=1: 3 start points.
# "loop" is the program's own clock around the time steps; "wall" is the whole program with start, reading and one save.
# The random forcing phases of a build are its own, so a run is not repeated number by number. The build was checked without them: code0 on Sol and on
# the PC agree to 7e-16 after 200 steps from the start of run 35. Here the saves are compared with run 35's: the difference comes from the phases only.
C=/scratch/bhwang10/masters-thesis-DMD-code; U=/scratch/bhwang10/k154; M=$U/drive_mirror; O=$M/long_160; [ "$DRY" = 1 ] && O=${O}_dry
B=$U/diablo_build_sol; N=20; WARM=3; [ "$DRY" = 1 ] && { N=3; WARM=1; }; CHECK=${CHECK:-35}
lscpu | grep "Model name"; bash -l $C/diablo_matlab/fortran_check/build_sol.sh $B || exit 1
PROF=-pg bash -l $C/diablo_matlab/fortran_check/build_sol.sh $B || exit 1
module load gcc/15.2.0; T=$(mktemp -d /tmp/kf160f.XXXXXX); mkdir -p $O
setup() { # folder, program, start file, steps, save interval
  mkdir -p $1; cp $3 $1/diablo.start; cp $M/long_run_7/input_per.dat $1/
  sed -E "s/^( +)[0-9]+( +0\.002 .*)$/\1$4\2/; s/^([[:space:]]+2[[:space:]]+)[0-9]+([[:space:]]+[0-9]+[[:space:]]+\.FALSE\..*)$/\1$5\2/" $M/long_run_7/input.dat > $1/input.dat
  grep -qE "^ +$4 +0\.002" $1/input.dat && grep -qE "^[[:space:]]+2[[:space:]]+$5[[:space:]]" $1/input.dat || { echo "input file not changed as planned"; exit 1; }; cp $B/$2/diablo $1/; }
setup $T/check randphase $M/long_run_$CHECK/diablo.start 1000 100
( cd $T/check && ./diablo > run.log 2>&1 ); tail -4 $T/check/run.log
python3 - $T/check $M/long_run_$CHECK <<'P'
import sys, glob, os, struct
def rd(f):
    b=open(f,'rb').read(); p=0; r=[]
    while p<len(b): n=struct.unpack_from('<i',b,p)[0]; r.append(b[p+4:p+4+n]); p+=n+8
    return r
import array
a,b=sys.argv[1:]; fs=sorted(glob.glob(a+'/diablo.saved.*')); print(len(fs),'saves'); worst=0
for f in fs:
    g=os.path.join(b,os.path.basename(f))
    if not os.path.exists(g): print('missing',g); continue
    x=rd(f)[-1]; y=rd(g)[-1]; m=len(x)//8*8; x=array.array('d',x[:m]); y=array.array('d',y[:m])
    d=(sum((p-q)**2 for p,q in zip(x,y))/sum(q*q for q in y))**.5; worst=max(worst,d); print(os.path.basename(f),len(x),'numbers, relative difference %.2e'%d)
print('largest relative difference %.2e'%worst)
P
setup $T/count randphase_pg $M/long_run_7/diablo.start 100 100
( cd $T/count && ./diablo > run.log 2>&1 && gprof -b -p ./diablo gmon.out > gprof.txt ); echo "calls in 100 steps:"; grep -E " [a-z_0-9]+_$" $T/count/gprof.txt | head -30; cp $T/count/gprof.txt $O/solver_fortran_calls.txt
# the start points of Code 160a: 51:20:n-40, 20 of them evenly spaced
ls $M/long_run_8 | grep '^diablo.saved' | sort > $T/files; python3 - $T/files $N <<'P' > $T/starts
import sys
f=open(sys.argv[1]).read().split(); og=list(range(51,len(f)-40+1,20)); N=20
rnd=lambda x:int(x+0.5); oo=[og[rnd(1+i*(len(og)-1)/(N-1))-1] for i in range(N)]
print('\n'.join('%d %s'%(o,f[o-1]) for o in oo[:int(sys.argv[2])]))
P
echo "start,file,loop_s,wall_s" > $O/time_solver_fortran.csv; j=0; first=$(head -1 $T/starts)
{ for ((i=0;i<WARM;i++)); do echo "$first"; done; cat $T/starts; } > $T/all
while read o f; do
  j=$((j+1)); setup $T/r$j randphase $M/long_run_8/$f 2000 2000; a=$(date +%s.%N); ( cd $T/r$j && ./diablo > run.log 2>&1 < /dev/null ); b=$(date +%s.%N)
  s=$(grep "Elapsed Time" $T/r$j/run.log | awk '{x=$NF+0; if (x<0) x+=86400; print x}'); grep -q "Hello world" $T/r$j/run.log || { echo "run $j did not finish"; tail $T/r$j/run.log; exit 1; }
  [ $j -gt $WARM ] && echo "$o,$f,$s,$(echo "$b-$a" | bc)" >> $O/time_solver_fortran.csv; mv $T/r$j/run.log $T/log_$j; /bin/rm $T/r$j/diablo.*
done < $T/all
/usr/bin/time -v true 2>/dev/null; cat $O/time_solver_fortran.csv
python3 - $O/time_solver_fortran.csv "$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)" $(hostname -s) $O/time_solver_fortran.json "$DRY" <<'P'
import sys, csv, json, statistics as s
r=list(csv.DictReader(open(sys.argv[1]))); l=[float(x['loop_s']) for x in r]; w=[float(x['wall_s']) for x in r]
json.dump(dict(name='solver (Fortran)',loop=l,wall=w,starts=[int(x['start']) for x in r],cores=1,hardware=sys.argv[2],node=sys.argv[3],dry=sys.argv[5]=='1'),open(sys.argv[4],'w'))
print('solver (Fortran): loop %.2f s [%.2f, %.2f], whole program %.2f s, %d start points, one core'%(s.median(l),min(l),max(l),s.median(w),len(l)))
P
echo "=== end $(date '+%I:%M %p')"
