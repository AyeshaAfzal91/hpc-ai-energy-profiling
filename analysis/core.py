import numpy as np, pandas as pd
MI300X_DIP_RULE=False
WLIM={'A40':300.,'A100':400.,'H100':500.,'H200':600.,'B300':1100.,'MI300X':750.}
def load(path='./runs_all.csv'):
    d=pd.read_csv(path)
    d=d[~(d.dir.isin(['Gromacs-H200-frequency','Gromacs-H200-powercap']))]   # artifact GROMACS-on-H200 folders duplicate AMBER
    d=d.dropna(subset=['power','perf']); d=d[d.perf>0]
    return d
def clean(s, lim=0.97, plateau=0.2, frac=0.8, use_frac=True):
    """s: one clock sweep sorted by setting. returns kept df, removed df"""
    s=s.sort_values('setting').reset_index(drop=True)
    gpu=s.gpu.iloc[0]
    s_out=s.iloc[:0]
    if gpu=='MI300X' and MI300X_DIP_RULE:   # v65 and earlier: single points with throughput >10 % below the interpolation of their neighbours, removed first.
        # v66: off; host-side stalls are removed from the runs instead (mi300x_steady.py)
        out=np.zeros(len(s),bool); f_=s.setting.values.astype(float); P_=s.perf.values
        for i in range(1,len(s)-1):
            if P_[i] < 0.9*(P_[i-1]+(P_[i+1]-P_[i-1])*(f_[i]-f_[i-1])/(f_[i+1]-f_[i-1])): out[i]=True
        s_out=s[out]; s=s[~out].reset_index(drop=True)
    keep=pd.Series((s.power< lim*WLIM[gpu]).values)
    f=s.setting.values.astype(float); W=s.power.values; P=s.perf.values
    fmax=f.max(); cut=None
    for i in range(1,len(s)):
        if use_frac and f[i] <= frac*fmax: continue
        df=(f[i]-f[i-1])/f[i-1]
        rp=((P[i]-P[i-1])/P[i-1])/df; rw=((W[i]-W[i-1])/W[i-1])/df
        if rp<plateau and rw<plateau: cut=i; break
    if cut is not None: keep.iloc[cut:]=False
    if gpu=='B300':     # the same plateau rule scanned upward from the lowest clock (120 MHz requested but not delivered)
        kk=np.where(keep.values)[0]
        for j in range(1,min(4,len(kk))):
            i0,i1=kk[j-1],kk[j]; df=(f[i1]-f[i0])/f[i0]
            if ((W[i1]-W[i0])/W[i0])/df<plateau and ((P[i1]-P[i0])/P[i0])/df<plateau: keep.iloc[kk[:j]]=False
    keep=keep.values
    return s[keep].reset_index(drop=True), pd.concat([s[~keep],s_out]).sort_values('setting').reset_index(drop=True)
def hinge_basis(f,ft): return np.column_stack([np.ones_like(f),f,np.clip(f-ft,0,None)**2])
def fit_lin_nonneg(X,y):
    beta,*_=np.linalg.lstsq(X,y,rcond=None)
    if beta[-1]<0:
        b2,*_=np.linalg.lstsq(X[:,:-1],y,rcond=None); beta=np.r_[b2,0.]
    r=y-X@beta; return beta,float(r@r)
def fit_hinge(f,W,step=5.):
    fs=np.sort(f); lo=fs[3]; hi=fs[-3]
    best=None
    for ft in np.arange(np.ceil(lo/step)*step, hi+1e-9, step):
        beta,sse=fit_lin_nonneg(hinge_basis(f,ft),W)
        if best is None or sse<best[1]: best=((beta[0],beta[1],beta[2],ft),sse)
    (W0,b1,a2,ft),sse=best
    return dict(W0=W0,b1=b1,a2=a2,ft=ft,sse=sse,rmse=np.sqrt(sse/len(f)),n=len(f))
def fit_kink(f,W,step=5.):
    fs=np.sort(f); lo=fs[3]; hi=fs[-3]; best=None
    for ft in np.arange(np.ceil(lo/step)*step, hi+1e-9, step):
        X=np.column_stack([np.ones_like(f),f,np.clip(f-ft,0,None),np.clip(f-ft,0,None)**2])
        beta,*_=np.linalg.lstsq(X,W,rcond=None); r=W-X@beta; sse=float(r@r)
        if best is None or sse<best[1]: best=(np.r_[beta,ft],sse)
    b,sse=best; return dict(W0=b[0],b1=b[1],delta=b[2],a2=b[3],ft=b[4],sse=sse)
def fit_segments(f,W,minseg=None):
    """prior model [1]: independent linear (f<ft) and quadratic W0h+a1 f+a2 (f-ft)^2 (f>=ft), split at measured clocks"""
    o=np.argsort(f); f=f[o]; W=W[o]; n=len(f); best=None
    ms = minseg if minseg else 3
    for k in range(ms, n-ms+1):
        ft=f[k]; fl,Wl=f[:k],W[:k]; fh,Wh=f[k:],W[k:]
        Xl=np.column_stack([np.ones_like(fl),fl]); bl,*_=np.linalg.lstsq(Xl,Wl,rcond=None)
        Xh=np.column_stack([np.ones_like(fh),fh,(fh-ft)**2]); bh,*_=np.linalg.lstsq(Xh,Wh,rcond=None)
        sse=float(((Wl-Xl@bl)**2).sum()+((Wh-Xh@bh)**2).sum())
        if best is None or sse<best[0]: best=(sse,bl,bh,ft)
    sse,bl,bh,ft=best
    return dict(W0=bl[0],b1=bl[1],W0h=bh[0],a1=bh[1],a2=bh[2],ft=ft,sse=sse)
def W_hinge(p,f): return p['W0']+p['b1']*f+p['a2']*np.clip(f-p['ft'],0,None)**2
def fit_perf(f,P):
    tau=1.0/P; X=np.column_stack([1.0/f,np.ones_like(f)])
    beta,*_=np.linalg.lstsq(X,tau,rcond=None)
    if beta[1]<0:
        c=float((X[:,0]@tau)/(X[:,0]@X[:,0])); beta=np.array([c,0.])
    pred=X@beta; r2=1-((tau-pred)**2).sum()/((tau-tau.mean())**2).sum()
    return dict(c=beta[0],m=beta[1],r2=r2)
def tau_model(q,f): return q['c']/f+q['m']
def model_opt(p,q,lo,hi,n=0,grid=None):
    g=np.linspace(lo,hi,4001) if grid is None else grid
    J=W_hinge(p,g)*tau_model(q,g)**(n+1)
    return float(g[np.argmin(J)])
def energy_curve(s):
    f=s.setting.values.astype(float); E=(s.power/s.perf).values
    return f,E
def interp_E(f,E,x):
    x=np.clip(x,f.min(),f.max()); return float(np.interp(x,f,E))
def regret(f,E,x): return interp_E(f,E,x)/E.min()-1
