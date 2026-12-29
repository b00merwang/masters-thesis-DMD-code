# is the carried vorticity a useful guess on the real flow? error against no change, with the size of each ring corrected, and with the velocity turned round
import sys, numpy as np, h5py, torch
sys.path[:0]=["../sol_162","../sol_159","."]
import physics162 as p; le=p.le; torch.set_num_threads(8)
from data import load_stats
P=p.Physics(load_stats("kf128_trainval.h5"),1); g=P.grid
with h5py.File("kf128_trainval.h5") as f: V=f["run_15/V"]; T=np.linspace(50,8800,24).astype(int); X=[torch.from_numpy(np.stack([V[t+s] for t in T])) for s in (-1,0,1)]
q0,q,q1=(le.velocity_to_state(x,g) for x in X); w=g.count*g.inside; ring=torch.round(g.k).long(); y=q1-q
E=lambda d:float(((d.abs()**2)*w).sum()/((q1.abs()**2)*w).sum())**.5
print("no change",E(y))
def fit(cols):                                                     # one real number per ring and column
    r=torch.zeros_like(y)
    for k in range(1,64):
        m=(ring==k)&g.inside; W=torch.sqrt(w[m]); A=torch.stack([torch.view_as_real(c[:,m]*W).flatten() for c in cols],1); b=torch.view_as_real(y[:,m]*W).flatten()
        s=torch.linalg.lstsq(A.double(),b.double()[:,None]).solution[:,0]; r[:,m]=sum(float(a)*c[:,m] for a,c in zip(s,cols))
    return y-r
print("state and last change, one number per ring each",E(fit([q,q-q0])))
class Back(le.Carried):
    def velocity(self,F): at=super().velocity(F); return lambda s,z,x: tuple(-a for a in at(s,z,x))
for name,C in (("path back",le.Carried),("velocity turned round",Back)):
    c=torch.fft.rfft2(C(g,2,False)([q,q-q0]))*g.inside; d=c[:,3]-q
    print(name,"raw",E(d-y),"with one number per ring for carried change and state",E(fit([d,q])))
    if C is le.Carried:
        for k in (1,2,3,4,5,8,12,20,30):
            m=(ring==k)&g.inside; n=lambda a:float((a[:,m].abs()**2*w[m]).sum())**.5; print("ring",k,"size %.3g no change %.3f raw %.3f"%(n(q1)/n(q1*0+1),n(y)/n(q1),n(d-y)/n(q1)), "size ratio next/carried %.3f"%(float((q1[:,m]*c[:,3][:,m].conj()).real.mul(w[m]).sum())/n(c[:,3])**2))
