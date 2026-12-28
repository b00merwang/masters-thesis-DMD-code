# Table and figure of accuracy against cost (Code 160): python cost_figures.py <npz of extract_157.py> <folder with the json files of long_160> <output folder>
# CPU columns stay empty until the files of the CPU runs are there. One forecast = 20 saves from one start point, the whole model (all seeds or samples).
import sys, os, csv, json, statistics as st, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.serif":["Latin Modern Roman","CMU Serif","cmr10","DejaVu Serif"],"axes.formatter.use_mathtext":True,"axes.unicode_minus":False,"font.size":9,"pdf.fonttype":42,
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8984","axes.linewidth":.7,"xtick.color":"#52514e","ytick.color":"#52514e","xtick.labelsize":8,"ytick.labelsize":8,"legend.frameon":False,"legend.fontsize":8})
z=np.load(sys.argv[1]); D,O=sys.argv[2:4]; ix={str(m):i for i,m in enumerate(z["models"])}
KEY={"EDMD":"edmd","two-scale":"twoscale","reservoir":"esn","FNO-64":"fno","FNO-128":"fno128","FNO-128 two saves":"fno128two","U-Net":"unet","diffusion":"diffusion","local EDMD":"local_a","local EDMD carried":"local_b"}
NAME={"EDMD":"EDMD","two-scale":"Two-scale EDMD","reservoir":"Reservoir computer","FNO-64":"FNO, 64 grid","FNO-128":"FNO, 128 grid","FNO-128 two saves":"FNO, 128 grid, two saves","U-Net":"U-Net","diffusion":"Diffusion model","local EDMD":"Local EDMD","local EDMD carried":"Local EDMD, carried vorticity"}
LSQ={"EDMD","two-scale","reservoir","local EDMD","local EDMD carried"}
# Q20 of the earlier models on runs 35 and 36: results_160d.mat, table B of PROTOCOL_160
OLD={"window DMD":.4977,"global DMD":.4932,"shift-equivariant window DMD":3.932,"state network, 20-step loss":.4549,"learned dictionary":.4294,"random features, rank 200":.2986,"random features, rank 1000":.2944,"shift-equivariant random features":.4741}
def load(n): f=os.path.join(D,n+".json"); return json.load(open(f)) if os.path.exists(f) else None
med=lambda v: None if v in (None,[]) else st.median(v) if isinstance(v,list) else v
R={}; times={}
for dev in ("gpu","cpu"):
    for f in ("time_matlab_","time_python_","time_160d_"):
        d=load(f+dev)
        if not d: print("not there yet:",f+dev); continue
        if dev=="cpu" and f=="time_160d_": times["old"]={r["name"]:s for r,s in zip(d["rows"],d["fit_seconds"])}
        for r in d["rows"]:
            q=R.setdefault(r["name"],dict(ops=r["ops_all"],fitted=r["fitted_one"]*(1 if r["name"]=="diffusion" else r["seeds"]),networks=5 if r["name"]=="diffusion" else r["seeds"])); assert q["ops"]==r["ops_all"] or abs(q["ops"]/r["ops_all"]-1)<1e-9,r["name"]
            if r["name"]=="diffusion": q["fitted"]=5*r["fitted_one"]
            q[dev]=med(r["all"]); q[dev+"_one"]=med(r["one"]); q[dev+"_peak"]=r["peak_bytes"]/1e9
fit={r["name"]:np.mean(np.atleast_1d(r["seconds"]))/3600 for r in load("fit_times_160")}; fit["two-scale"]=fit["EDMD"]+fit.pop("two-scale, small part")
for n,q in R.items():
    if n in KEY: q["Q20"]=float(z["tab_Q20"][ix[KEY[n]],0]); q["fit_h"]=fit[n]; q["table"]="A"
    elif n in OLD: q["Q20"]=OLD[n]; s=times.get("old",{}).get(n); q["fit_h"]=None if s is None else s/3600; q["table"]="B"
for n in KEY: assert n in R,n
F=load("time_solver_fortran"); so=R.pop("solver (MATLAB)",None); sol=[]
if so: sol.append(("solver (MATLAB)",so["ops"],so["cpu"]))
if F: sol.append(("solver (Fortran)",None,st.median(F["loop"])))
rows=sorted(((n,q) for n,q in R.items() if "Q20" in q),key=lambda t:(t[1]["table"],t[1]["Q20"]))
with open(O+"/cost_table.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow("table,model,Q20,operations,gpu_s,cpu_s,gpu_s_one,cpu_s_one,fitted_numbers,networks_or_seeds,fit_hours_one,gpu_peak_gb".split(","))
    g=lambda v:"" if v is None else f"{v:.4g}"
    for n,q in rows: w.writerow([q["table"],n]+[g(q.get(k)) for k in ("Q20","ops","gpu","cpu","gpu_one","cpu_one")]+[q["fitted"],q["networks"],g(q["fit_h"]),g(q.get("gpu_peak"))])
    for n,o,t in sol: w.writerow(["C",n,"",g(o),"",g(t)]+[""]*6)
def fmt(v,): 
    if v is None: return "--"
    e=int(np.floor(np.log10(v))); return f"${v/10**e:.1f}\\times 10^{{{e}}}$"
sec=lambda v:"--" if v is None else f"{v:.0f}" if v>=99.5 else f"{v:.2g}" if v>=.001 else f"{v:.1g}"
with open(O+"/cost_table.tex","w") as f:
    f.write("\\begin{tabular}{|l|l|l|l|l|l|l|}\n\\hline\nModel & $Q_{20}$ & Operations & GPU (s) & CPU (s) & Fitted numbers & Fit (h) \\\\\n\\hline\n")
    for n,q in rows:
        if q["table"]=="A": f.write(f"{NAME[n]} & {'unbounded' if q['Q20']>1 else format(q['Q20'],'.3f')} & {fmt(q['ops'])} & {sec(q.get('gpu'))} & {sec(q.get('cpu'))} & {fmt(q['fitted'])} & {q['fit_h']:.1f} \\\\\\hline\n")
    for n,o,t in sol: f.write(f"{'Flow solver, MATLAB' if 'MATLAB' in n else 'Flow solver, Fortran (1 core)'} & -- & {fmt(o)} & -- & {sec(t)} & -- & -- \\\\\\hline\n")
    f.write("\\end{tabular}\n")
# figure: Q20 against operations and against GPU time
P=dict(edmd=(-2,-11,"right"),esn=(6,5,"left"),fno=(7,4,"left"),fno128two=(7,-3,"left"),unet=(7,4,"left"),diffusion=(-7,-3,"right"),local_a=(7,-3,"left"),local_b=(-7,-3,"right"))
S=dict(edmd="EDMD and two-scale",esn="Reservoir",fno="FNO, 64 grid",fno128two="FNO, 128 grid,\ntwo saves",unet="U-Net",diffusion="Diffusion",local_a="Local EDMD",local_b="Local EDMD,\ncarried vorticity")
f,a=plt.subplots(1,2,figsize=(6.5,3.7),sharey=True,constrained_layout=True)
f2,a2=plt.subplots(figsize=(4.6,3.7),constrained_layout=True)
for ax,k,xl in ((a[0],"ops","operations for one forecast"),(a[1],"gpu","seconds for one forecast on one A100"),(a2,"cpu","seconds for one forecast on 8 CPU cores")):
    if so and k in ("ops","cpu"):      # the flow solver has no error of its own: a line at its cost
        ax.axvline(so[k],color="#8a8984",lw=1,ls=(0,(4,2)),zorder=1); ax.annotate("flow solver",(so[k],2.0 if k=="ops" else 16),xytext=(-3,0),textcoords="offset points",ha="right",va="center",fontsize=7.5,color="#52514e")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(color="#e4e3df",lw=.6); ax.set_axisbelow(True); ax.set_xlabel(xl); ax.minorticks_off()
    for n,q in rows:
        if q["Q20"]>1 or q.get(k) is None: continue
        if q["table"]=="B": ax.plot(q[k],100*q["Q20"],"o",ms=5,mfc="white",mec="#8a8984",mew=1.1); continue
        m=KEY[n]; ax.plot(q[k],100*q["Q20"],"o" if n in LSQ else "s",ms=7,color="#2a78d6" if n in LSQ else "#eda100",mec="white",mew=.8,zorder=3)
        if m=="twoscale": continue   # the same point as EDMD, named there
        dx,dy,ha=P[m]
        if k=="gpu" and m=="local_b": dx,ha=7,"left"
        if k=="gpu" and m=="unet": dx,dy,ha=-7,-3,"right"
        if k=="gpu" and m=="local_a": dx,dy,ha=-7,-3,"right"
        if k=="gpu" and m=="fno128two": dx,dy,ha=-7,-6,"right"
        if k=="gpu" and m=="fno": dx,dy,ha=7,-1,"left"
        if k=="cpu": dx,dy,ha=dict(local_b=(-7,-3,"right"),unet=(0,-12,"right"),local_a=(7,3,"left"),fno=(7,3,"left"),fno128two=(7,-3,"left"),esn=(7,3,"left"),edmd=(-2,-11,"right"),diffusion=(-7,-3,"right"))[m]
        ax.annotate(S[m],(q[k],100*q["Q20"]),xytext=(dx,dy),textcoords="offset points",ha=ha,va="center",fontsize=7.5,linespacing=1)
for ax in (a[0],a2): ax.set_ylabel("relative error up to lead time 4"); ax.yaxis.set_major_formatter(lambda v,p:f"{v:g}%"); ax.set_yticks([2,5,10,20,50]); ax.set_ylim(1.8,65)
a[0].plot([],[],"o",ms=7,color="#2a78d6",mec="white",label="Least-squares models"); a[0].plot([],[],"s",ms=7,color="#eda100",mec="white",label="Neural networks"); a[0].plot([],[],"o",ms=5,mfc="white",mec="#8a8984",mew=1.1,label="Earlier models")
f.legend(*a[0].get_legend_handles_labels(),loc="outside lower center",ncol=3)
f2.legend(*a[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,columnspacing=1,handletextpad=.3)
for g,n in ((f,"compare_cost"),(f2,"compare_cost_cpu")): g.savefig(f"{O}/{n}.pdf",bbox_inches="tight"); g.savefig(f"{O}/{n}.png",bbox_inches="tight",dpi=200)
print(open(O+"/cost_table.csv").read()); print(open(O+"/cost_table.tex").read())
