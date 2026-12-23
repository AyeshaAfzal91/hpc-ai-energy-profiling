import numpy as np, sympy as sp
f,ft,W0,b1,a2,fs,n=sp.symbols('f f_t W_0 b_1 a_2 f_s n',positive=True)
W=W0+b1*f+a2*(f-ft)**2
# Cor1
print('Cor1:',sp.simplify(sp.expand(W-f*sp.diff(W,f)-(W0-a2*(f**2-ft**2)))))
# EDnP general
expr=sp.expand(f*sp.diff(W,f)-(n+1)*W); target=(1-n)*a2*f**2+n*(2*a2*ft-b1)*f-(n+1)*(W0+a2*ft**2)
print('EDnP poly:',sp.simplify(expr+target))  # fW'-(n+1)W = -(target)
# Eq6
s6=sp.solve(sp.Eq(expr.subs(n,1),0),f); print('Eq6:',[sp.simplify(x-2*(W0+a2*ft**2)/(2*a2*ft-b1)) for x in s6])
# Cor2 cubic: W'(f^2+fs f) - W fs
cub=sp.expand(sp.diff(W,f)*(f**2+fs*f)-W*fs); print('cubic:',sp.simplify(cub-(2*a2*f**3+(b1-2*a2*ft+a2*fs)*f**2-(W0+a2*ft**2)*fs)))
# Eq8 linear regime EDnP
Wl=W0+b1*f; eW=f*sp.diff(Wl,f)/Wl; eP=fs/(f+fs)
q=sp.together(eW-(n+1)*eP); num=sp.numer(q); print('Eq8 numerator:',sp.factor(num))
# Thm2
fE=sp.sqrt(ft**2+W0/a2); Pi=W0/(a2*ft**2)
print('Thm2 elast:',sp.simplify(sp.diff(sp.log(fE),W0)*W0-sp.Rational(1,2)*Pi/(1+Pi)))
d=sp.symbols('d'); g=W/f; ser=sp.series((g.subs(f,fE+d))/(g.subs(f,fE)),d,0,3).removeO()
print('Thm2 flat coeff d^2:',sp.simplify(ser.coeff(d,2)-a2/W.subs(f,fE)), ' d^1:',sp.simplify(ser.coeff(d,1)))
# Thm3(i)
k=sp.symbols('kappa',positive=True); Wk=W0+b1*f+k*b1*(f-ft)**2; fEk=sp.sqrt(ft**2+W0/(k*b1)); Ws=Wk.subs(f,fEk)
lhs=sp.diff(sp.log(Ws),b1)*b1; Pik=W0/(k*b1*ft**2); rhs=1-W0/Ws-sp.Rational(1,2)*Pik/(1+Pik)
import random
for _ in range(3):
    vals={W0:random.uniform(50,100),b1:random.uniform(0.02,0.15),k:random.uniform(1e-3,7e-3),ft:random.uniform(900,1200)}
    print('Thm3(i) num check:',float(lhs.subs(vals)),float(rhs.subs(vals)))
# ---- numeric brute force: clamp law & closed forms
rng=np.random.default_rng(1); worst=dict(e5=0,e6=0,e7=0,cub=0,e8=0,clamp0=0,clamp1=0); cnt=0
def argmin(F,lo,hi,N=200001):
    x=np.linspace(lo,hi,N); return x[np.argmin(F(x))]
for t in range(400):
    ft_=rng.uniform(800,1300); W0_=rng.uniform(40,110); b1_=rng.uniform(0.02,0.2); a2_=b1_*rng.uniform(1e-3,8e-3)
    fs_=ft_*10**rng.uniform(np.log10(0.03),np.log10(30)); fB_=rng.choice([rng.uniform(100,ft_*0.6),rng.uniform(ft_,2.5*ft_)])
    Wf=lambda x: W0_+b1_*x+a2_*np.clip(x-ft_,0,None)**2
    lo,hi=10.,6000.
    fcb=[argmin(lambda x:Wf(x)/x,lo,hi),argmin(lambda x:Wf(x)/x**2,lo,hi)]
    e5=np.sqrt(ft_**2+W0_/a2_); worst['e5']=max(worst['e5'],abs(e5-fcb[0]))
    if 2*a2_*ft_>b1_:
        e6=2*(W0_+a2_*ft_**2)/(2*a2_*ft_-b1_)
        if e6<hi: worst['e6']=max(worst['e6'],abs(e6-fcb[1]))
    c_=1.0; m_=c_/fs_
    tau=lambda x:c_/x+m_
    fm0=argmin(lambda x:Wf(x)*tau(x),lo,hi); fm1=argmin(lambda x:Wf(x)*tau(x)**2,lo,hi)
    Lam=W0_*fs_/(b1_*ft_**2)
    if Lam<1: worst['e7']=max(worst['e7'],abs(ft_*np.sqrt(Lam)-fm0))
    else:
        r=np.roots([2*a2_,b1_-2*a2_*ft_+a2_*fs_,0,-(W0_+a2_*ft_**2)*fs_]); r=r[np.isreal(r)].real; r=r[r>0][0]
        worst['cub']=max(worst['cub'],abs(r-fm0))
    if fs_<b1_*ft_**2/(b1_*ft_+2*W0_):
        e8=0.5*(fs_+np.sqrt(fs_**2+8*fs_*W0_/b1_)); worst['e8']=max(worst['e8'],abs(e8-fm1))
    taub=lambda x:c_/x+m_*np.maximum(1,fB_/x)
    for nn,fm in [(0,fm0),(1,fm1)]:
        bf=argmin(lambda x:Wf(x)*taub(x)**(nn+1),lo,hi)
        cl=min(fcb[nn],max(fB_,fm)); worst['clamp%d'%nn]=max(worst['clamp%d'%nn],abs(bf-cl))
    cnt+=1
print('brute force over',cnt,'random cases, max |closed form - argmin| [MHz] (grid step %.3f):'%((6000-10)/200000),{k:round(v,3) for k,v in worst.items()})
