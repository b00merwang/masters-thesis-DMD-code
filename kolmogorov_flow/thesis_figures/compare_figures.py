# Figures of the common test (Code 157e): python compare_figures.py <npz of extract_157.py> <output folder>
import sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.serif":["Latin Modern Roman","CMU Serif","cmr10","DejaVu Serif"],"axes.formatter.use_mathtext":True,"axes.unicode_minus":False,"font.size":9,"pdf.fonttype":42,
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8984","axes.linewidth":.7,"xtick.color":"#52514e","ytick.color":"#52514e","xtick.labelsize":8,"ytick.labelsize":8,"legend.frameon":False,"legend.fontsize":8})
z=np.load(sys.argv[1]); O=sys.argv[2]; M=[str(m) for m in z["models"]]; ALL=M+["persistence","climatology"]
NAME={"edmd":"EDMD","twoscale":"Two-scale EDMD","local_a":"Local EDMD","local_b":"Local EDMD, carried vorticity","esn":"Reservoir computer","fno":"FNO, 64 grid","fno128":"FNO, 128 grid","fno128two":"FNO, 128 grid, two saves","diffusion":"Diffusion model","unet":"U-Net","persistence":"Persistence","climatology":"Climatology"}
SHORT=dict(NAME,local_b="Local EDMD,\ncarried vorticity",fno128two="FNO, 128 grid,\ntwo saves",esn="Reservoir\ncomputer",twoscale="Two-scale\nEDMD",diffusion="Diffusion\nmodel")
C=["#2a78d6","#1baf7a","#eda100","#e34948","#4a3aa7"]
G=[("Least-squares models",["edmd","twoscale","esn","local_a","local_b"]),("Neural networks",["fno","fno128","fno128two","diffusion","unet"])]
COL={m:C[i] for _,g in G for i,m in enumerate(g)}; LS=["-",(0,(5,1.5)),(0,(1.2,1.2)),(0,(6,1.5,1.2,1.5)),"-"]; STY={m:LS[i] for _,g in G for i,m in enumerate(g)}
grey="#8a8984"; rb=LinearSegmentedColormap.from_list("rb",[(0,0,1),(1,1,1),(1,0,0)],256); dt=.2; ix={m:i for i,m in enumerate(ALL)}
def save(f,n): f.savefig(f"{O}/{n}.pdf",bbox_inches="tight",dpi=300); f.savefig(f"{O}/{n}.png",bbox_inches="tight",dpi=200); plt.close(f)
def grid(a): a.grid(axis="y",color="#e4e3df",lw=.6); a.set_axisbelow(True)
h=np.arange(1,41); th=h*dt
def lines(a,Y,g,x=th):
    for m in g: a.plot(x,Y[:,ix[m]],color=COL[m],ls=STY[m],lw=1.7,label=NAME[m])
def top(*Y):     # a forecast that grows without bound leaves the plot instead of squeezing the others
    return min(np.nanmax([np.nanmax(y) for y in Y])*1.15,2)
# 1 error against lead
f,a=plt.subplots(1,2,figsize=(6.5,3),sharey=True,constrained_layout=True)
lo=np.nanmin(z["qc"][:,:10])*.8
for ax,(t,g) in zip(a,G):
    grid(ax); lines(ax,z["qc"],g); ax.plot(th,z["qc"][:,ix["persistence"]],color=grey,lw=1.1,label="No change"); ax.set_yscale("log"); ax.set_ylim(lo,top(z["qc"][:,:11])); ax.set_xlim(0,8); ax.set_title(t,fontsize=10); ax.set_xlabel("lead time")
    ax.axvline(4,color="#c9c8c3",lw=.8,zorder=0); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.27),ncol=1,handlelength=3)
a[0].set_ylabel("relative error up to this lead"); save(f,"compare_error_by_lead")
# 2 Q20 with intervals
o=sorted(ALL[:11],key=lambda m:z["tab_Q20"][ix[m],0]); f,ax=plt.subplots(figsize=(6.2,3.3),constrained_layout=True)
for j,m in enumerate(o):
    if z["tab_Q20"][ix[m],0]>1:      # a model whose forecasts grow without bound from some start points
        ax.annotate("grows without bound from some start points",(100,j),xytext=(-14,0),textcoords="offset points",ha="right",va="center",fontsize=8.5); ax.plot(100,j,">",color="#2a78d6" if m in G[0][1] else "#eda100",ms=7); continue
    v,l,u=100*z["tab_Q20"][ix[m]]; s=100*z["tab1_Q20"][ix[m],0]; c="#2a78d6" if m in G[0][1] else "#eda100" if m in G[1][1] else grey
    ax.plot([l,u],[j,j],color=c,lw=2.4,solid_capstyle="round"); ax.plot(v,j,"o",color=c,ms=7,mec="white",mew=1); ax.annotate(f"{v:.2f}%" if v<10 else f"{v:.1f}%",(u,j),xytext=(7,0),textcoords="offset points",va="center",fontsize=8.5)
ax.set_yticks(range(len(o)),["No change" if m=="persistence" else NAME[m] for m in o],fontsize=9); ax.tick_params(axis="y",length=0); ax.invert_yaxis(); ax.set_xscale("log"); ax.xaxis.set_major_formatter(lambda x,p:f"{x:g}%"); ax.grid(axis="x",color="#e4e3df",lw=.6); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
l,u=ax.get_xlim(); ax.set_xlim(l,u*1.5); ax.set_xlabel("relative error up to lead time 4 (20 saves), with 95% interval")
for n,c in (("Least-squares models","#2a78d6"),("Neural networks","#eda100")): ax.plot([],[],"o-",color=c,lw=2.4,ms=7,mec="white",label=n)
ax.legend(loc="lower left" if z["tab_Q20"][ix[o[-1]],0]>.1 else "upper right",fontsize=8); save(f,"compare_q20")
# 3 large and small scales
f,a=plt.subplots(2,2,figsize=(6.5,5),sharex=True,sharey=True,constrained_layout=True)
for r,(k,n) in enumerate((("qL","large scales (200 modes)"),("qS","small scales (the rest)"))):
    for ax,(t,g) in zip(a[r],G):
        grid(ax); lines(ax,z[k],g); ax.plot(th,z[k][:,ix["persistence"]],color=grey,lw=1.1,label="No change"); ax.set_yscale("log"); ax.set_xlim(0,8); ax.set_ylim(min(np.nanmin(z["qL"][:,:10]),np.nanmin(z["qS"][:,:10]))*.8,top(z["qL"][:,:11],z["qS"][:,:11])); ax.set_title(f"{t}, {n}",fontsize=9)
for ax in a[1]: ax.set_xlabel("lead time"); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.27),handlelength=3)
for ax in a[:,0]: ax.set_ylabel("relative error at this lead")
save(f,"compare_scales")
# 4 energy spectra
f,a=plt.subplots(2,2,figsize=(6.5,5.2),sharex=True,sharey=True,constrained_layout=True); kk=np.arange(z["spec"].shape[0]); L=list(z["spec_leads"].astype(int))
for r,l in enumerate((5,20)):
    for ax,(t,g) in zip(a[r],G):
        grid(ax); ax.plot(kk[1:],z["spec"][1:,L.index(l),0],color="black",lw=2.6,alpha=.35,label="True flow")
        for m in g: ax.plot(kk[1:],np.maximum(z["spec"][1:,L.index(l),1+M.index(m)],1e-30),color=COL[m],ls=STY[m],lw=1.4,label=NAME[m])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1,84); T=z["spec"][1:84,:,0]; ax.set_ylim(T.min()*.1,T.max()*4); ax.set_title(f"{t}, lead time {l*dt:g}",fontsize=9)
for ax in a[1]: ax.set_xlabel("wavenumber"); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.27),handlelength=3)
for ax in a[:,0]: ax.set_ylabel("kinetic energy")
save(f,"compare_spectra")
# 5 example forecasts: vorticity
W={m:z["w_"+m].astype(float) for m in ["truth"]+M}; c=np.percentile(abs(W["truth"]),99.5)
def fields(ms,name,leads=(5,20,40)):
    f,a=plt.subplots(len(leads),len(ms),figsize=(6.5,6.5/len(ms)*len(leads)+.35),constrained_layout=True)
    for r,l in enumerate(leads):
        for j,m in enumerate(ms):
            ax=a[r,j]; im=ax.imshow(np.clip(W[m][l],-1e3,1e3),origin="lower",cmap=rb,vmin=-c,vmax=c,interpolation="bilinear"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(True)
            if r==0: ax.set_title("True flow" if m=="truth" else SHORT[m],fontsize=7.5)
            if j==0: ax.set_ylabel(f"lead time {l*dt:g}",fontsize=8)
    cb=f.colorbar(im,ax=a,shrink=.55,pad=.01,extend="both",aspect=25); cb.set_label("vorticity",fontsize=8); cb.ax.tick_params(labelsize=7,length=2); save(f,name)
fields(["truth"]+G[0][1],"compare_fields_least_squares"); fields(["truth"]+G[1][1],"compare_fields_neural")
# 6 long free runs: energy of the large and the small scales against the training runs
f,a=plt.subplots(2,5,figsize=(6.5,3.1),sharex=True,sharey=True,constrained_layout=True)
for ax,m in zip(a.flat,G[0][1]+G[1][1]):
    grid(ax); n=len(z[f"free_{m}_eL"]); t=np.arange(1,n+1)*dt
    ax.axhline(1,color=grey,lw=1); ax.plot(t,np.clip(z[f"free_{m}_eS"]/z["EtrS"],1e-4,1e4),color="#eda100",lw=.7,label="small scales"); ax.plot(t,np.clip(z[f"free_{m}_eL"]/z["EtrL"],1e-4,1e4),color="#2a78d6",lw=.7,label="large scales"); ax.set_yscale("log"); ax.set_ylim(.02,50); ax.set_title(SHORT[m],fontsize=8)
for ax in a[1]: ax.set_xlabel("time",fontsize=8)
f.supylabel("energy / training mean",fontsize=9); H,Lb=a[0,0].get_legend_handles_labels(); g=f.legend(H,Lb,loc="outside lower center",ncol=2); [q.set_linewidth(2) for q in g.get_lines()]; save(f,"compare_free_runs")
print("figures of",str(z["start"]))
