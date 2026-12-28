# Figures of Sections 3, 4, 6, 7 and the operation counts of Section 8, from saved results. No forecast is made here except the toy example.
# python section_figures.py <folder with the json files of the results> <folder with curves.json, phase_data.json, spectrum_data.mat, figures_111_data.mat>
#   <folder of the Code 157 tuning files> <npz of extract_157.py> <cost_table.csv> <output folder>
import sys, csv, glob, json, os, numpy as np, scipy.io as sio, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.serif":["Latin Modern Roman","CMU Serif","cmr10","DejaVu Serif"],"axes.formatter.use_mathtext":True,"axes.unicode_minus":False,"font.size":9,"pdf.fonttype":42,
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8984","axes.linewidth":.7,"xtick.color":"#52514e","ytick.color":"#52514e","xtick.labelsize":8,"ytick.labelsize":8,"legend.frameon":False,"legend.fontsize":8,"axes.titlesize":9.5})
J,X,T,N,CT,O=sys.argv[1:7]; HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,"..","results")
B,G,Y,R,V="#2a78d6","#1baf7a","#eda100","#e34948","#4a3aa7"; grey="#8a8984"; LS=["-",(0,(5,1.5)),(0,(1.2,1.2)),(0,(6,1.5,1.2,1.5))]; rb=LinearSegmentedColormap.from_list("rb",[(0,0,1),(1,1,1),(1,0,0)],256)
jl=lambda n: json.load(open(f"{J}/{n}.json")); table=lambda f: list(csv.DictReader(open(f)))
def save(f,n): f.savefig(f"{O}/{n}.pdf",bbox_inches="tight",dpi=300); f.savefig(f"{O}/{n}.png",bbox_inches="tight",dpi=200); plt.close(f)
def grid(a,ax="y"): a.grid(axis=ax,color="#e4e3df",lw=.6); a.set_axisbelow(True); a.minorticks_off()
def sub(n=1,m=1,w=6.5,h=2.9,**k): return plt.subplots(n,m,figsize=(w,h),constrained_layout=True,**k)
def below(ax,n=1,y=-.24,**k): ax.legend(loc="upper center",bbox_to_anchor=(.5,y),ncol=n,handlelength=2.6,**k)
pct=lambda v,p:f"{v:g}%"

# ---- Section 3: a map that is linear in (x1, x2, x1^2): x1' = 0.9 x1, x2' = 0.5 x2 + x1^2 (data as in koopman_toy_example.m)
rng=np.random.default_rng(1); step=lambda x:np.array([.9*x[0],.5*x[1]+x[0]**2]); A,C=[],[]
for i in range(60):
    x=2*rng.random(2)-1
    for t in range(25): A.append(x); x=step(x); C.append(x)
A,C=np.array(A).T,np.array(C).T; psi=lambda x:np.array([x[0],x[1],x[0]**2]); D=C@np.linalg.pinv(A); K=psi(C)@np.linalg.pinv(psi(A)); assert abs(K-[[.9,0,0],[0,.5,1],[0,0,.81]]).max()<1e-12
x=np.array([.9,-.6]); tr=[x]; d=[x]; p=psi(x); e=[p]
for t in range(15): tr.append(step(tr[-1])); d.append(D@d[-1]); e.append(K@e[-1])
tr,d,e=map(np.array,(tr,d,e)); f,a=sub(1,2,h=2.7); a[0].plot(tr[:,1],color="black",lw=3,alpha=.35,label="true map"); a[0].plot(d[:,1],color=Y,ls=LS[1],lw=1.7,label="DMD"); a[0].plot(e[:,1],"o",color=B,ms=4,label=r"EDMD with $x_1^2$")
grid(a[0]); a[0].set_xlabel("step"); a[0].set_ylabel(r"$x_2$"); below(a[0],3); th=np.linspace(0,2*np.pi,400); a[1].plot(np.cos(th),np.sin(th),color=grey,lw=.8); a[1].plot([.9,.5,.81],[0]*3,"x",color="black",ms=9,mew=1.4,label="exact")
w=np.linalg.eigvals(D); a[1].plot(w.real,w.imag,"D",color=Y,ms=5,label="DMD"); w=np.linalg.eigvals(K); a[1].plot(w.real,w.imag,"o",mfc="none",mec=B,ms=8,mew=1.5,label="EDMD"); a[1].set_xlim(.35,1.08); a[1].set_ylim(-.3,.3); a[1].set_xlabel(r"Re $\lambda$"); a[1].set_ylabel(r"Im $\lambda$"); grid(a[1],"both"); below(a[1],3,columnspacing=1); save(f,"koopman_toy")

# ---- Section 4: phase portraits
PH={p["name"]:p for p in json.load(open(f"{X}/phase_data.json"))}; lab=dict(scalar=("scalar signal","$v$","$dv/dt$"),pulsating=("pulsating flow","$b$","$db/dt$"),periodic=("periodic kinematic flow","$b_1$","$db_1/dt$"),irrational=("irrational kinematic flow","$b_1$","$b_2$"))
def orbit(ax,x,t): ax.plot(x[0],x[1],color="#c9c8c3",lw=.6,zorder=1); return ax.scatter(x[0],x[1],c=t[:len(x[0])],s=3,cmap="viridis",zorder=2,rasterized=True,lw=0)
f,a=sub(2,4,h=3.7)
for i,(k,(n,x,y)) in enumerate(lab.items()):
    p=PH[k]; orbit(a[0,i],np.array(p["x"]),p["t"]); s=orbit(a[1,i],np.array(p["a"]),p["ta"]); a[0,i].set_title(n,fontsize=9); a[0,i].set_xlabel(x,labelpad=1); a[0,i].set_ylabel(y,labelpad=0); o=(r"$\tilde A_k$",r"$\tilde A_{k+1}$") if i<2 else (r"$\tilde A_{11}$",r"$\tilde A_{21}$"); a[1,i].set_xlabel(o[0],labelpad=1); a[1,i].set_ylabel(o[1],labelpad=0)
for ax in a.flat: ax.tick_params(labelsize=7); ax.locator_params(nbins=4)
save(f,"phase_synthetic"); p=PH["kolmogorov"]; f,a=sub(1,2,h=2.8); s=orbit(a[0],np.array(p["x"]),p["t"]); orbit(a[1],np.array(p["a"]),p["ta"]); a[0].set_xlabel("POD coordinate 1"); a[0].set_ylabel("POD coordinate 2"); a[1].set_xlabel("operator entry 1"); a[1].set_ylabel("operator entry 2"); a[0].set_title("State"); a[1].set_title("Window operator"); s.set_clim(0,max(p["t"])); a[1].collections[0].set_clim(0,max(p["t"])); c=f.colorbar(s,ax=a,shrink=.8,pad=.02); c.set_label("time"); save(f,"phase_kolmogorov")

# ---- Section 6: synthetic flows
CV=json.load(open(f"{X}/cost_160f/curves.json")) if os.path.exists(f"{X}/cost_160f/curves.json") else json.load(open(f"{X}/curves.json")); th=np.arange(1,60)*.02
def st(m):
    for k,s in {"measured":("later window operators (from test data)","black",(0,(1.2,1.2)),1.6),"persistence":("persistence",grey,"-",1.1),"frozen":("last operator kept",Y,LS[1],1.7),"mean fitted":("mean operator",G,LS[3],1.4),"snapshot network":("network for snapshots, then refit",B,"-",1.9),"delay":("delay DMD for snapshots, then refit",V,LS[1],1.7),"current state":("network for operators, sees the state",R,LS[1],1.7),"operator network":("network for operators",R,"-",1.9)}.items():
        if k in m: return s
f,a=sub(2,2,h=5); H={}
for ax,fl,t in zip(a.flat,("Scalar signal, window 10","Pulsating flow","Periodic kinematic flow","Irrational kinematic flow"),("scalar signal","pulsating flow","periodic kinematic flow","irrational kinematic flow")):
    for q in CV:
        if q["flow"]==fl:
            n,c,l,w=st(q["model"]); y=np.array(q["curve"])
            if y.max()<1e-10: continue
            H[n]=ax.plot(th,y,color=c,ls=l,lw=w,zorder=1 if c in("black",grey) else 2)[0]
    grid(ax); ax.set_yscale("log"); ax.set_title(t); ax.set_ylim(5e-4,20); ax.set_xlim(0,1.18)
for ax in a[1]: ax.set_xlabel("lead time")
for ax in a[:,0]: ax.set_ylabel("relative error at this lead")
f.legend(H.values(),H.keys(),loc="outside lower center",ncol=2); save(f,"synthetic_errors")
f,a=sub(1,2,h=2.6)
for ax,fl,ms,t in ((a[0],"Pulsating flow",("frozen","operator network"),"pulsating flow"),(a[1],"Irrational kinematic flow",("current state","operator network, past","snapshot network"),"irrational kinematic flow")):
    Q=[q for q in CV if q["flow"]==fl]; tr=np.array(Q[0]["truth"]); ax.plot(th,tr,color="black",lw=3.2,alpha=.35,label="true flow")
    for q in Q:
        if any(m in q["model"] for m in ms): n,c,l,w=st(q["model"]); ax.plot(th,q["pred"],color=c,ls=l,lw=w,label=n)
    r=np.ptp(tr); ax.set_ylim(tr.min()-.6*r,tr.max()+.6*r); grid(ax); ax.set_title(t); ax.set_xlabel("lead time"); below(ax)
a[0].set_ylabel("velocity at one point"); save(f,"synthetic_forecasts")
# window operators of the Kolmogorov flow, run 3 (Codes 75, 76, 77, 81, 83)
h=np.array([1,5,10,20]); f,a=sub(1,2,h=2.8); g=lambda r,k:[float(r[f"{k}_{i}"]) for i in h]
F={r["method"]:g(r,"standard_Q") for q in ("long_81/field_table.csv","long_83/field_table.csv","long_76/validation_table.csv","long_76/summary_table.csv") if os.path.exists(f"{RES}/{q}") for r in table(f"{RES}/{q}")}
P={r["method"]:g(r,"operator_error") for q in ("long_81/operator_table.csv","long_83/operator_table.csv") for r in table(f"{RES}/{q}")}
S=[("Frozen DMD","last operator kept, and both\noperator networks",Y,LS[1]),("Feedback DMD (Oakley)","feedback DMD",V,LS[3]),("State-loss NN + refit","network for snapshots, then refit",B,"-"),("Persistence","persistence",grey,"-"),("Measured future operators","later window operators",  "black",LS[2])]
for ax,Z,t,yl in ((a[0],F,"forecast of the flow","relative error up to this lead"),(a[1],P,"forecast of the operator","relative operator error")):
    for m,n,c,l in S:
        k=[x for x in Z if x.startswith(m)]
        if k: ax.plot(h*.2,Z[k[0]],"o",ls=l,color=c,lw=1.6,ms=4,label=n)
    grid(ax); ax.set_title(t); ax.set_xlabel("lead time"); ax.set_ylabel(yl)
a[0].set_yscale("log"); a[0].set_yticks([.1,.2,.5,1,2]); a[0].yaxis.set_major_formatter(lambda v,p:f"{v:g}"); a[1].set_ylim(0,.75); below(a[0]); save(f,"window_operator_errors")

# ---- Section 7
W=table(f"{RES}/twin_test/twin_table.csv"); f,ax=sub(w=4.6,h=2.9); t=.2*np.array([float(r["snapshots_ahead"]) for r in W])
for k,n,c,l in (("persistence_change","change of the flow itself",grey,"-"),("A_vs_B1","runs 1 and 2",B,"-"),("A_vs_B2","runs 1 and 3",G,LS[1]),("B1_vs_B2","runs 2 and 3",V,LS[2])): ax.plot(t,[float(r[k]) for r in W],color=c,ls=l,lw=1.7,label=n)
ax.set_yscale("log"); grid(ax); ax.set_xlabel("time after the same start"); ax.set_ylabel("relative difference"); below(ax,2); save(f,"twin_experiment")
Q=sio.loadmat(f"{X}/figures_111_data.mat",squeeze_me=True)["Qh"]; t=.2*np.arange(1,21); f,ax=sub(w=4.8,h=3)
for i,n,c,l,w in ((0,"persistence",grey,"-",1.1),(1,"global DMD","black",LS[2],1.4),(2,"neural network, 1-step loss",Y,LS[1],1.6),(4,"learned dictionary, 1-step loss",B,LS[1],1.6),(3,"neural network, 20-step loss",Y,"-",3.4),(5,"learned dictionary, 20-step loss",B,"-",1.5)): ax.plot(t,Q[i],color=c,ls=l,lw=w,label=n)
grid(ax); ax.set_ylim(0,.68); ax.set_xlabel("lead time"); ax.set_ylabel("relative error at this lead"); below(ax,2,-.2); save(f,"learned_coordinates")
L=jl("158_long_158_results"); q=[.4426,.4359,.4199,.4043,.3879,.3522,.3078]; n=[50,100,200,500,1000,2000,5000]; f,ax=sub(w=4.6,h=2.9); ax.plot(n,q,"o-",color=B,lw=1.7,ms=5,label="random features"); ax.plot(100,.4124,"s",color=Y,ms=7,label="learned features (100)"); ax.axhline(.4124,color=Y,lw=1,ls=LS[1]); ax.plot(20000,.2804,"o",mfc="white",mec=B,ms=6,label="random features, fully tuned (20000)")
ax.set_xscale("log"); grid(ax); ax.set_ylim(.25,.47); ax.set_xlabel("number of features"); ax.set_ylabel("$Q_{20}$, run 29"); below(ax,2); save(f,"random_vs_learned")
# input scaling (Code 119) and size of the final EDMD (Code 157a, hold-out, one seed)
run=[3,4,6,7]; f,a=sub(1,2,h=2.9); s=[.4145,.4741,.3813,.4855]; b=[.3878,.4494,.3515,.4400]; pe=[.5106,.5712,.4755,.5886]
for y,n,c,m in ((pe,"persistence",grey,"D"),(s,"every coordinate scaled to size 1",Y,"s"),(b,"scaled by energy",B,"o")): a[0].plot(range(4),y,m,color=c,ms=6,label=n)
for i in range(4): a[0].plot([i,i],[b[i],s[i]],color="#c9c8c3",lw=1.4,zorder=0)
a[0].set_xticks(range(4),[f"run {i}" for i in run]); a[0].set_xlim(-.5,3.5); a[0].set_ylim(.3,.62); grid(a[0]); a[0].set_ylabel("$Q_{20}$"); a[0].set_title("scaling of the inputs"); below(a[0])
for r,c,l,m in ((200,Y,LS[1],"s"),(1000,B,"-","o"),(2000,V,LS[2],"D")):
    q=[min(np.nanmin(np.atleast_1d(sio.loadmat(g,squeeze_me=True)["v"]["q"].item().astype(float))) for g in glob.glob(f"{T}/long_157a/eval/R_{r}_{k}_*.mat")) for k in (30000,60000,120000)]; print("rank",r,np.round(q,4)); a[1].plot((3e4,6e4,12e4),q,m,ls=l,color=c,lw=1.7,ms=5,label=f"POD rank {r}")
a[1].set_xscale("log"); a[1].set_xticks((3e4,6e4,12e4),("30000","60000","120000")); grid(a[1]); a[1].set_xlabel("random features"); a[1].set_ylabel("hold-out $Q_{20}$"); a[1].set_title("size of the model"); below(a[1]); save(f,"scaling_and_rank")
# jumps (Code 116), re-lifting (Code 123)
f,ax=sub(w=4.4,h=2.8); s=[1,2,4,5]
for y,n,c,l,m in (((.5177,.5144,.5165,.5196),"random features, run 3",B,"-","o"),((.5941,.5913,.5950,.5990),"random features, run 4",B,LS[1],"o"),((.5271,.5184,.5110,.5098),"learned features, run 3",Y,"-","s"),((.6068,.5962,.5870,.5854),"learned features, run 4",Y,LS[1],"s")): ax.plot(s,y,m,ls=l,color=c,lw=1.6,ms=5,label=n)
ax.set_xticks(s); grid(ax); ax.set_ylim(.48,.63); ax.set_xlabel("snapshots per step of the model"); ax.set_ylabel("relative error at lead time 4"); below(ax,2); save(f,"jumps_between_snapshots")
f,a=sub(1,2,h=2.7,sharey=True)
for ax,k,r,t in ((a[0],(.3878,.4494,.3515,.4400),(.3634,.4268,.3189,.4013),"random features"),(a[1],(.4250,.4866,.3926,.4848),(.4528,.5149,.4188,.5135),"learned features")):
    for i in range(4): ax.annotate("",(i,r[i]),(i,k[i]),arrowprops=dict(arrowstyle="-",color="#c9c8c3",lw=1.4))
    ax.plot(range(4),k,"s",color=Y,ms=6,label="powers of $K$"); ax.plot(range(4),r,"o",color=B,ms=6,label="re-lifted at every step"); ax.set_xticks(range(4),[f"run {i}" for i in run]); ax.set_xlim(-.5,3.5); ax.set_ylim(.28,.55); grid(ax); ax.set_title(t); below(ax,2,-.14)
a[0].set_ylabel("$Q_{20}$"); save(f,"relifting")
# stochastic forecaster (Codes 121, 124)
f,a=sub(1,3,h=2.7); x=np.arange(4)
def dots(ax,ys,t,ref=None):
    for y,n,c,m in ys: ax.plot(x,y,m,color=c,ms=6,label=n)
    if ref is not None: ax.axhline(ref,color="black",lw=.9,ls=LS[2])
    ax.set_xticks(x,["3","4","6","7"]); ax.set_xlabel("run"); ax.set_xlim(-.5,3.5); grid(ax); ax.set_title(t); below(ax,1,-.27)
dots(a[0],(((.560,.646,.543,.668),"one forecast",Y,"s"),((.414,.479,.384,.475),"ensemble",B,"o")),"energy score"); a[0].set_ylim(0,.75)
dots(a[1],(((.66,.73,.70,.64),"noise as fitted",Y,"s"),((.86,.88,.95,.82),"noise times 1.5",B,"o")),"spread over error",1); a[1].set_ylim(0,1.15)
dots(a[2],(((.82,.77,.83,.83),"one forecast",Y,"s"),((1.01,1.03,1.04,1.03),"ensemble members",B,"o")),"distance from the mean",1); a[2].set_ylim(0,1.15); save(f,"stochastic_forecaster")
# two-scale model (Code 150, run 30)
f,ax=sub(w=4.6,h=2.9); h=[1,2,5,10,20,40]
for y,n,c,l,m in (((.663,.260,.021,.007,.004,.003),"two-scale EDMD",B,"-","o"),((.577,.111,-.345,-.504,-.992,-1.83),"EDMD",Y,LS[1],"s"),((.618,.223,-.015,-.003,0,0),"each coordinate from its own past",V,LS[2],"D")): ax.plot(np.array(h)*.2,y,m,ls=l,color=c,lw=1.6,ms=5,label=n)
ax.axhline(0,color="black",lw=.8); ax.set_xscale("log"); ax.set_xticks([.2,.4,1,2,4,8],["0.2","0.4","1","2","4","8"]); grid(ax); ax.set_ylim(-2,1); ax.set_xlabel("lead time"); ax.set_ylabel("skill for the small scales"); below(ax,2); save(f,"two_scale_skill")
# local dictionaries: hold-out error against the number of passes (Code 159, seed 1)
f,a=sub(1,2,h=2.8)
for ax,k,t in ((a[0],"a-4096-2-1-0.5-1-64_s1","random features"),(a[1],"b-12-3-0-2-128_s1","carried vorticity")):
    s=json.load(open(f"{T}/long_159/{k}.json"))["scores"]
    for l,c,m in (("1",V,"D"),("5",B,"o"),("20",Y,"s")): ax.plot([q["passes"] for q in s],[100*q["Q"][l] for q in s],m+"-",color=c,lw=1.6,ms=5,label=f"lead time {.2*int(l):g}")
    ax.set_yscale("log"); ax.set_yticks([.1,.2,.5,1,2,5] if ax is a[0] else [.1,1,10,100]); ax.yaxis.set_major_formatter(pct); grid(ax); ax.set_ylim(*((.6,6) if ax is a[0] else (.1,400))); ax.set_title(t); ax.set_xlabel("passes"); ax.set_xticks([q["passes"] for q in s]); below(ax,3,columnspacing=1)
a[0].set_ylabel("hold-out error up to this lead"); save(f,"local_passes")
# predictability (Code 122, run 3, four starts)
P=jl("122_long_122_results"); E=np.array(P["E"]).mean(-1) if np.ndim(P["E"])==3 else None; print("122 at t=4:",dict(zip(P["names"],np.round(E[:,19],4))),"model",np.mean(P["Em"],1)[19]); t=.2*np.arange(1,41); f,ax=sub(w=4.8,h=3.1); I=P["names"].index
for y,n,c,l in ((np.mean(P["Em"],1),"best model of that time (random features)",Y,"-"),(E[I("T200")],"solver, started from 200 POD modes",R,LS[1]),(E[I("P2")],"solver, 1% error at the start",G,LS[3]),(E[I("P4")],"solver, 0.01% error at the start",B,"-"),(np.mean(P["Edata"],1),"solver, no error at the start",V,LS[2])): ax.plot(t,y,color=c,ls=l,lw=1.7,label=n)
ax.set_yscale("log"); grid(ax); ax.set_ylim(1e-4,1.2); ax.set_xlim(0,8); ax.set_xlabel("lead time"); ax.set_ylabel("relative error at this lead"); below(ax,1,-.19); save(f,"predictability_limit")
# spectrum and modes (learned dictionary with the 20-step loss, Code 98, seed 1)
S=sio.loadmat(f"{X}/spectrum_data.mat",squeeze_me=True); f,ax=sub(w=4.6,h=3.4); th=np.linspace(-1.2,1.2,300); ax.plot(np.cos(th),np.sin(th),color=grey,lw=.9,label="unit circle"); ax.scatter(S["reG"],S["imG"],s=9,color=Y,alpha=.8,lw=0,label="global DMD")
z=4+220*S["share20"]/S["share20"].max(); k=S["share20"]>0; ax.scatter(S["reLam"],S["imLam"],s=5,color=B,lw=0); ax.scatter(S["reLam"][k],S["imLam"][k],s=z[k],color=B,alpha=.55,lw=0); ax.scatter([],[],s=30,color=B,alpha=.7,label="EDMD, size: share of forecast")
ax.set_xlim(.55,1.04); ax.set_ylim(-.42,.42); ax.set_aspect("equal"); grid(ax,"both"); ax.set_xlabel(r"Re $\lambda$"); ax.set_ylabel(r"Im $\lambda$"); below(ax,2,-.16); save(f,"koopman_spectrum")
kx=np.fft.fftfreq(256,1/256); f,a=sub(1,3,h=2.6)
for i,ax in enumerate(a):
    m=S["modes"][:,:,:,i]; w=np.real(np.fft.ifft2(1j*kx[:,None]*np.fft.fft2(m[:,:,1])-1j*kx[None,:]*np.fft.fft2(m[:,:,0]))); c=np.abs(w).max(); l=complex(S["reLam"][S["top"][i]-1],S["imLam"][S["top"][i]-1]); ax.imshow(w.T,origin="lower",cmap=rb,vmin=-c,vmax=c,extent=(0,2*np.pi,0,2*np.pi)); ax.set_title(rf"$|\lambda|={abs(l):.4f}$, share {100*S['share20'][S['top'][i]-1]:.0f}%"); ax.set_xticks([0,np.pi,2*np.pi],["0",r"$\pi$",r"$2\pi$"]); ax.set_yticks([0,np.pi,2*np.pi],["0",r"$\pi$",r"$2\pi$"]); ax.set_xlabel("$x$"); [q.set_visible(True) for q in ax.spines.values()]
a[0].set_ylabel("$z$"); save(f,"koopman_modes")

# ---- Section 8: error against operations, one fit and the whole model
z=np.load(N); M=[str(m) for m in z["models"]]; C={r["model"]:r for r in table(CT)}; f,ax=sub(w=6,h=3.7)
for m,k,n,c,d in (("local EDMD carried","local_b","Local EDMD,\ncarried vorticity",B,(-8,-3,"right")),("local EDMD","local_a","Local EDMD",B,(8,-3,"left")),("EDMD","edmd","EDMD and two-scale",B,(-1,-12,"right")),("reservoir","esn","Reservoir computer",B,(8,2,"left")),("FNO-64","fno","FNO, 64 grid",Y,(8,4,"left")),("FNO-128 two saves","fno128two","FNO, 128 grid, two saves",Y,(8,-2,"left")),("U-Net","unet","U-Net",Y,(9,-4,"left")),("diffusion","diffusion","Diffusion model",Y,(4,-12,"right"))):
    o=float(C[m]["operations"]); s=dict(diffusion=80).get(m,1 if "carried" in m else 5); i=M.index(k); y,y1=100*z["tab_Q20"][i,0],100*z["tab1_Q20"][i,0]
    if s>1: ax.plot([o/s,o],[y1,y],color=c,lw=1.1,alpha=.7,zorder=1); ax.plot(o/s,y1,"o",mfc="white",mec=c,mew=1.4,ms=6,zorder=2)
    ax.plot(o,y,"o",color=c,ms=7,mec="white",mew=.8,zorder=3); ax.annotate(n,(o,y),xytext=d[:2],textcoords="offset points",ha=d[2],va="center",fontsize=8,linespacing=1)
so=float(C["solver (MATLAB)"]["operations"]); ax.axvline(so,color=grey,lw=.9,ls=LS[1],zorder=0); ax.annotate("flow solver",(so,14),xytext=(4,0),textcoords="offset points",fontsize=8,color="#52514e")
ax.set_xscale("log"); ax.set_yscale("log"); grid(ax,"both"); ax.set_yticks([2,5,10,20,50]); ax.yaxis.set_major_formatter(pct); ax.set_ylim(1.9,60); ax.set_xlim(2.5e9,3e16); ax.set_xlabel("operations for one forecast up to lead time 4"); ax.set_ylabel("relative error up to lead time 4")
for n,c,mf in (("least squares",B,B),("neural network",Y,Y),("one fit or sample",grey,"white"),("whole model",grey,grey)): ax.plot([],[],"o",mfc=mf,mec=c,mew=1.4,ms=6,label=n)
below(ax,4,-.17,columnspacing=1.2); save(f,"compare_operations")
print("done")
