# Flow pictures (snapshot, evolution) and the data-split diagram: python flow_figures.py flow_run1.bin (from export_flow_run1.m)
import sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.serif":["Latin Modern Roman","CMU Serif","cmr10","DejaVu Serif"],"axes.formatter.use_mathtext":True,"axes.unicode_minus":False,"font.size":10,"pdf.fonttype":42})
W=np.memmap(sys.argv[1],"<f4","r",shape=(401,256,256)) # t,z,x
rb=LinearSegmentedColormap.from_list("rb",[(0,0,1),(1,1,1),(1,0,0)],256)
k=np.fft.fftfreq(256,1/256); kx,kz=k[None,:],k[:,None]; k2=kx**2+kz**2; k2[0,0]=1
def vel(w):
    h=np.fft.fft2(w); h[0,0]=0; return np.fft.ifft2(1j*kz*h/k2).real, np.fft.ifft2(-1j*kx*h/k2).real
def pan(ax,F,c,lab=True):
    im=ax.imshow(F,origin="lower",cmap=rb,vmin=-c,vmax=c,extent=(0,2*np.pi,0,2*np.pi),interpolation="bilinear")
    t=[0,np.pi,2*np.pi]; ax.set_xticks(t,["$0$",r"$\pi$",r"$2\pi$"]); ax.set_yticks(t,["$0$",r"$\pi$",r"$2\pi$"]); ax.tick_params(length=2)
    return im
def save(f,n): f.savefig(n+".pdf",bbox_inches="tight",dpi=300); f.savefig(n+".png",bbox_inches="tight",dpi=200); plt.close(f)
w=np.array(W[0],float); u,v=vel(w)
chk=np.fft.ifft2(1j*kx*np.fft.fft2(v)-1j*kz*np.fft.fft2(u)).real; print("curl check",np.abs(chk-(w-w.mean())).max(),"u rms",u.std(),"w rms",v.std(), "div",np.abs(np.fft.ifft2(1j*kx*np.fft.fft2(u)+1j*kz*np.fft.fft2(v))).max())
print("mode22 x,z order |.|^2 of (kx,kz)=(2,2),(2,-2):",[abs(np.fft.fft2(w)[b,2]/65536)**2 for b in(2,-2)])
# 1 snapshot
f,a=plt.subplots(1,3,figsize=(6.5,2.35),constrained_layout=True)
cu=max(abs(u).max(),abs(v).max()); cw=np.percentile(abs(W[::20]),99.5); print("limits",cu,cw)
for ax,F,c,n in zip(a,(u,v,w),(cu,cu,cw),(r"velocity $u$",r"velocity $w$",r"vorticity $\omega$")):
    im=pan(ax,F,c); ax.set_title(n,fontsize=10); ax.set_xlabel("$x$",labelpad=0)
    cb=f.colorbar(im,ax=ax,shrink=.72,pad=.03,extend="both" if c==cw else "neither"); cb.ax.tick_params(labelsize=7,length=2)
a[0].set_ylabel("$z$",labelpad=0); save(f,"kolmogorov_snapshot")
# 2 evolution
f,a=plt.subplots(2,3,figsize=(6.5,4.35),constrained_layout=True,sharex=True,sharey=True)
for ax,i in zip(a.flat,(0,1,5,10,20,40)):
    im=pan(ax,W[i],cw); ax.set_title("$t = t_0$" if i==0 else f"$t = t_0 + {i*.2:.1f}$",fontsize=10)
for ax in a[1]: ax.set_xlabel("$x$",labelpad=0)
for ax in a[:,0]: ax.set_ylabel("$z$",labelpad=0)
cb=f.colorbar(im,ax=a,shrink=.7,pad=.02,extend="both"); cb.set_label(r"vorticity $\omega$"); cb.ax.tick_params(labelsize=8,length=2); save(f,"kolmogorov_evolution")
# 3 splits
C={"tr":"#2a78d6","ho":"#eda100","te":"#1baf7a","old":"#b9b7b0"}
rows=[("Training","fit the models","tr",[1,2,10,11,12,13,14,15],"about 73,500 snapshots"),("Hold-out","tune the models","ho",[8,9],"about 10,000 snapshots"),
 ("Test","score once, after all choices are fixed","te",list(range(16,37)),"about 5,000 snapshots per run"),("Earlier codes","hold-out and tests up to Code 127","old",[3,4,5,6,7],"")]
f=plt.figure(figsize=(6.5,3.15)); ax=f.add_axes([0,0,1,1]); ax.set_xlim(0,6.5); ax.set_ylim(0,3.15); ax.axis("off"); y=3.05; s=.31; g=.04; x0=2.3
for n,d,c,R,q in rows:
    nl=(len(R)-1)//11+1
    ax.text(.05,y-.10,n,fontsize=11,va="center",weight="normal"); ax.text(.05,y-(.24 if "after" in d else .33),d.replace(", after",",\nafter"),fontsize=8,va="top" if "\n" in d.replace(", after",",\nafter") else "center",color="#52514e")
    for j,r in enumerate(R):
        x=x0+(j%11)*(s+g); yy=y-s-(j//11)*(s+g); ax.add_patch(Rectangle((x,yy),s,s,fc=C[c],ec="none",alpha=1)); ax.text(x+s/2,yy+s/2,str(r),ha="center",va="center",fontsize=8.5,color="white" if c=="tr" else "black")
        if r in(35,36): ax.add_patch(Rectangle((x+.012,yy+.012),s-.024,s-.024,fc="none",ec="black",lw=1.4))
    if q: ax.text(x0,y-nl*(s+g)-.09,q+(".  Outlined: common test of all models" if c=="te" else ""),fontsize=8,color="#52514e",va="center")
    y-=nl*(s+g)+.36
save(f,"data_splits")
