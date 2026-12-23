from pathlib import Path
import ctypes
import hashlib
import json
import struct
import subprocess
import tempfile
import numpy as np
from scipy.io import savemat

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent if HERE.name == 'verification' else Path('/workspace/scratch/671748314050/outputs/diablo_matlab')
WORK = Path(tempfile.mkdtemp(prefix='diablo_reference_'))

def source_state(path):
    b = Path(path).read_bytes()
    n = struct.unpack_from('<I',b)[0]
    nx,ny,nz,npd,t,step = struct.unpack_from('<qqqqdq',b,4)
    assert n == 48 and struct.unpack_from('<I',b,n+4)[0] == n
    off = n+8
    n2 = struct.unpack_from('<I',b,off)[0]
    assert struct.unpack_from('<I',b,off+4+n2)[0] == n2
    a = np.frombuffer(b,dtype='<c16',count=n2//16,offset=off+4).copy()
    a = a.reshape((nx//3+1,2*(nz//3)+1,3),order='F')
    return dict(nx=nx,nz=nz,time=t,step=step,u=a[:,:,0],omega=a[:,:,1],w=a[:,:,2])

def operators(nx,nz,nu=.001,dt=.002,lx=6.2832,lz=6.2832):
    pi = float(np.float32(4)*np.arctan(np.float32(1)))
    kx=np.arange(nx//3+1)[:,None]*(2*pi)/lx
    # Explicit parentheses avoid Python's floor-division rule for negatives.
    kz=np.r_[np.arange(nz//3+1),np.arange(-(nz//3),0)][None,:]*(2*pi)/lz
    k2=kx*kx+kz*kz
    inv=np.zeros_like(k2); inv[k2>0]=1/k2[k2>0]
    rad=np.trunc(np.sqrt(k2))
    with np.errstate(divide='ignore'):
        damping=(np.float32(1)/(rad*rad).astype(np.float32)).astype(float)
    h=dt*(np.array([8,2,5],dtype=np.float32)/np.float32(15)).astype(float)
    zi=np.r_[np.arange(nz//3+1),np.arange(nz-nz//3,nz)]
    return dict(nx=nx,nz=nz,kx=kx,kz=kz,k2=k2,inv=inv,damping=damping,h=h,
                beta=[1,25/8,9/4],zeta=[0,-17/8,-5/4],zi=zi,nu=nu,dt=dt)

def forward(a,o):
    b=np.fft.fft(a,axis=0)/o['nx']
    b=np.fft.fft(b[:o['nx']//3+1,:],axis=1)/o['nz']
    return b[:,o['zi']]

def inverse(a,o):
    b=np.zeros((o['nx']//3+1,o['nz']),complex); b[:,o['zi']]=a
    b=np.fft.ifft(b,axis=1)*o['nz']
    # NumPy irfft independently supplies FFTW's real x transform semantics.
    z=np.zeros((o['nx']//2+1,o['nz']),complex); z[:b.shape[0],:]=b
    return np.fft.irfft(z,n=o['nx'],axis=0)*o['nx']

def step(state,o):
    s={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in state.items()}
    old_n=np.zeros_like(s['omega']); old_t=np.zeros_like(s['omega'])
    for stage in range(3):
        h=o['h'][stage]; a=o['nu']*h/2
        rhs=(1-a*o['k2'])*s['omega']
        rt=(1-a*o['k2'])*s['theta']
        if stage:
            rhs+=o['zeta'][stage]*h*old_n
            rt+=o['zeta'][stage]*h*old_t
        u=inverse(-1j*o['kz']*s['psi'],o)
        w=inverse(1j*o['kx']*s['psi'],o)
        om=inverse(s['omega'],o); th=inverse(s['theta'],o)
        n=-1j*o['kx']*forward(u*om,o)-1j*o['kz']*forward(w*om,o)
        nt=-1j*o['kx']*forward(u*th,o)-1j*o['kz']*forward(w*th,o)
        s['omega']=(rhs+o['beta'][stage]*h*n)/(1+a*o['k2']+h*o['damping'])
        s['psi']=-s['omega']*o['inv'];s['psi'][0,0]=0
        s['theta']=(rt+o['beta'][stage]*h*nt)/(1+a*o['k2'])
        if stage==2:
            f=s['omega'][2,2];power=(f*f.conjugate()).real
            s['omega'][2,2]=f*np.sqrt(2.5/power)
            s['u']=forward(u,o);s['w']=forward(w,o)
        old_n=n;old_t=nt
    s['step']+=1;s['time']+=o['dt']
    return s

def main():
    report={}
    s=source_state(PACKAGE/'cases/case1/diablo.start');o=operators(s['nx'],s['nz'])
    s['psi']=-s['omega']*o['inv'];s['psi'][0,0]=0
    s['theta']=np.zeros_like(s['omega']);s['u'][0,0]=0;s['w'][0,0]=0
    initial=s
    records={}
    for n in range(1,11):
        s=step(s,o)
        if n in (1,10):
            for name in ['omega','psi','u','w','theta']:
                records[f'{name}_{n}']=s[name]
            records[f'time_{n}']=s['time']; records[f'step_{n}']=s['step']
    report['case1_initial_header']={k:initial[k] for k in ['nx','nz','step','time']}
    report['case1_after_10_steps']={
        'time':s['time'],'step':s['step'],
        'forced_coefficient_power':float(abs(s['omega'][2,2])**2),
        'omega_norm':float(np.linalg.norm(s['omega'])),
        'stale_streamfunction_difference':float(np.linalg.norm(s['psi']+s['omega']*o['inv'])),
        'source_velocity_vs_current_omega':float(np.linalg.norm(s['u']-1j*o['kz']*s['omega']*o['inv']))}
    rng=np.random.default_rng(73)
    physical=rng.normal(size=(o['nx'],o['nz']))
    c=forward(physical,o);back=inverse(c,o)
    report['packed_transform_roundtrip']=float(np.max(np.abs(forward(back,o)-c)))
    weights=np.full(c.shape,2.);weights[0,:]=1.
    report['parseval_error']=float(abs(np.mean(back*back)-np.sum(weights*abs(c)**2)))
    report['source_damping_axis_mode_one']=bool(np.isinf(o['damping'][1,0]))
    report['source_pi']=float(np.float32(4)*np.arctan(np.float32(1)))
    report['source_h_over_dt']=(o['h']/o['dt']).tolist()
    # Independent C99: literal loop translation and direct trigonometric DFTs.
    libpath=WORK/'reference_step.so'
    result=subprocess.run(['gcc','-std=c99','-O2','-shared','-fPIC',str(HERE/'reference_step.c'),'-lm','-o',str(libpath)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    lib=ctypes.CDLL(str(libpath))
    f=lib.reference_step
    f.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
    n=12;small=operators(n,n)
    x=np.arange(n)[:,None]*2*np.pi/n;z=np.arange(n)[None,:]*2*np.pi/n
    om=np.cos(x+z)+.2*np.sin(2*x+2*z)+.15*np.sin(3*x-2*z)
    th=.2*np.sin(x-2*z)+.1*np.cos(2*x+z)
    sh=forward(om,small);ph=-sh*small['inv']
    st=dict(omega=sh.copy(),psi=ph.copy(),u=np.zeros_like(sh),w=np.zeros_like(sh),theta=forward(th,small),step=0,time=0.)
    ca=np.ascontiguousarray(sh.ravel(order='F'));cp=np.ascontiguousarray(ph.ravel(order='F'))
    cu=np.zeros_like(ca);cw=np.zeros_like(ca)
    for _ in range(3):
        f(n,n,ca.ctypes.data,cp.ctypes.data,cu.ctypes.data,cw.ctypes.data)
        st=step(st,small)
    errors={k:float(np.max(abs(a.reshape(sh.shape,order='F')-st[k]))) for k,a in [('omega',ca),('psi',cp),('u',cu),('w',cw)]}
    report['independent_C99_direct_DFT_3_step_errors']=errors
    assert max(errors.values())<2e-12,errors
    # One-step nonzero passive-scalar reference for MATLAB's self-check.
    small_state=dict(omega=sh.copy(),psi=ph.copy(),u=np.zeros_like(sh),w=np.zeros_like(sh),theta=forward(th,small),step=0,time=0.)
    small_next=step(small_state,small)
    for k in ['omega','psi','u','w','theta']:
        records['small_initial_'+k]=small_state[k];records['small_next_'+k]=small_next[k]
    records['small_n']=n
    records['reference_description']='NumPy float64 reference, checked against independent C99 scalar loops with direct DFTs. Not a Fortran executable or MATLAB runtime comparison.'
    verification=PACKAGE/'verification';verification.mkdir(exist_ok=True)
    savemat(verification/'reference.mat',records,do_compression=True)
    report['scope']='Independent numerical checks. Neither original Intel Fortran/FFTW2 nor MATLAB executed here.'
    (verification/'independent_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
