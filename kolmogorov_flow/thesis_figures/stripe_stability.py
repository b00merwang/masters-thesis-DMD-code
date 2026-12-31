# Stability of the stripes w = a exp(2ix+2iz) + c.c., an exact solution of the vorticity equation, against small disturbances (wave by wave, linear)
import numpy as np
def growth(a,nu=1e-3,damp=True,N=24,both=False):
    """largest growth rate of a disturbance of the stripes  a e^{i(2x+2z)} + c.c., over all waves of the box"""
    best=[]; seen=set()
    for qx in range(-2,3):
        for qz in range(-24,25):
            ms=[(qx+2*n,qz+2*n) for n in range(-N,N+1)]; key=min(ms,key=lambda m:(m[0]**2+m[1]**2,m))
            if key in seen or key[0]==key[1] and key[0]%2==0: continue
            seen.add(key); A=np.zeros((len(ms),)*2)
            for i,(x,z) in enumerate(ms):
                k2=x*x+z*z
                if k2==0: A[i,i]=-1e3; continue
                A[i,i]=-nu*k2-(1/int(np.sqrt(k2))**2 if damp else 0)
                for s in (1,-1):
                    j=i-s
                    if 0<=j<len(ms):
                        mx,mz=ms[j]; m2=mx*mx+mz*mz
                        if m2: A[i,j]-=a*s*(2*mz-2*mx)*(1/8-1/m2)
            w,v=np.linalg.eig(A); k=w.real.argmax(); best.append((w[k].real,abs(w[k].imag),key,ms,v[:,k]))
    best.sort(key=lambda t:-t[0]); return best
if __name__=='__main__':
    a=np.sqrt(2.5)
    for N in (12,24,40): b=growth(a,N=N); print(N,[(round(t[0],4),round(t[1],3),t[2]) for t in b[:5]])
    lo,hi=0,2
    for _ in range(40):
        m=(lo+hi)/2; lo,hi=(m,hi) if growth(m,N=10)[0][0]<0 else (lo,m)
    U=2*hi/np.sqrt(8); print('critical a',hi,'peak speed',U,'at',2*a/np.sqrt(8),'ratio',a/hi)
    # check: classical value, no damping, long box: Re = U/(nu k) -> sqrt 2; here largest box mode allowed
    lo,hi=0,.1
    for _ in range(40):
        m=(lo+hi)/2; lo,hi=(m,hi) if growth(m,N=10,damp=False)[0][0]<0 else (lo,m)
    U=2*hi/np.sqrt(8); print('no damping: Re_c = U/(nu k)',U/(1e-3*np.sqrt(8)))
