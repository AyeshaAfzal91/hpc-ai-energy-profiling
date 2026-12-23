"""Two data figures for Eqs. (7)-(14): (A) optimum and optimal power vs. activity; (B) energy, EDP, ED2P and slowdown budget on one sweep."""
import os, sys, json; A=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,A)
from core import *
from subcap import save_panels
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','TeX Gyre Termes'],'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.5,'axes.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.4,'lines.linewidth':1.2,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,
 'axes.titlesize':7.5,'axes.titlelocation':'left'})
G=['A40','A100','H100','H200']; COL=dict(zip(G,['#257de0','#f47230','#00b894','#f2a600'])); MK=dict(zip(G,['o','s','^','D'])); INK='#191919'; GRAY='#666666'
R=pd.read_csv(A+'/results.csv'); M=R[(R.code!='FIRESTARTER')&R.gpu.isin(G)].copy()
out={}
# ---------------- Figure A: optimum and optimal power vs activity
fig,ax=plt.subplots(1,2,figsize=(3.5,1.9),gridspec_kw=dict(wspace=0.42),sharey=True)
for g in G:
    s=M[M.gpu==g]; b=s.b1.values; X=np.column_stack([np.ones_like(b),b]); a0,ka=np.linalg.lstsq(X,s.a2.values,rcond=None)[0]
    W0=s.W0.median(); ft=s.ft.median(); bb=np.linspace(b.min()*0.9,b.max()*1.1,200)
    fpred=np.sqrt(ft**2+W0/(a0+ka*bb)); Wpred=W0+bb*fpred+(a0+ka*bb)*(fpred-ft)**2
    fm=s.fstar.median(); Wm=s.Wstar.median()
    ax[0].scatter(s.b1,s.fstar/fm,s=10,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,zorder=3,label=g)
    ax[0].plot(bb,fpred/fm,color=COL[g],lw=0.9)
    ax[1].scatter(s.b1,s.Wstar/Wm,s=10,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,zorder=3)
    ax[1].plot(bb,Wpred/Wm,color=COL[g],lw=0.9)
    out[g]=dict(cv_f=float(s.fstar.std()/s.fstar.mean()),cv_W=float(s.Wstar.std()/s.Wstar.mean()),b1_range=float(b.max()/b.min()))
for a in ax: a.set_xlabel('floor slope $b_1$ [W/MHz]'); a.axhline(1,color=GRAY,lw=0.5,ls=':')
ax[0].set_ylabel('relative to GPU median'); ax[0].set_ylim(0.3,1.75)
ax[0].set_title('(a) optimal clock'); ax[1].set_title('(b) optimal power')
ax[0].legend(frameon=False,loc='upper right',ncol=2,handletextpad=0.1,columnspacing=0.5,borderaxespad=0.1)
save_panels(fig,A+'/figs_out/fig_activity'); fig.savefig('/tmp/fig_activity.png',dpi=250); plt.close(fig)
# ---------------- Figure B: metrics on one sweep
d=load(); fr=d[d['mode']=='frequency']; key=('GROMACS','H100','stmv_pme_nvt')
s=fr[(fr.code==key[0])&(fr.gpu==key[1])&(fr.bench==key[2])]; k,rm=clean(s)
f=k.setting.values.astype(float); W=k.power.values; P=k.perf.values
p=fit_hinge(f,W); q=fit_perf(f,P)
g=np.linspace(f.min(),f.max(),4001); Wg=W_hinge(p,g); tg=tau_model(q,g)
fE=model_opt(p,q,f.min(),f.max(),0,g); fD=model_opt(p,q,f.min(),f.max(),1,g); fD2=model_opt(p,q,f.min(),f.max(),2,g)
feq7=np.sqrt(p['ft']**2+p['W0']/p['a2']); fedp_cf=2*(p['W0']+p['a2']*p['ft']**2)/(2*p['a2']*p['ft']-p['b1'])
fmax=f.max(); x=0.10; fx=q['c']/((1+x)*tau_model(q,fmax)-q['m']); fxs=max(fE,fx)
fig,ax=plt.subplots(2,1,figsize=(3.4,3.0),gridspec_kw=dict(hspace=0.55),sharex=False)
a=ax[0]; tm=1/P
for n,ls,lab in [(0,'-','energy $W\\tau$'),(1,'--','EDP $W\\tau^2$'),(2,':','ED$^2$P $W\\tau^3$')]:
    J=Wg*tg**(n+1); a.plot(g,J/J.min(),color=INK,ls=ls,lw=1.0,label=lab)
    Jm=W*tm**(n+1); a.scatter(f,Jm/Jm.min(),s=7,color=['#1f5fbf','#c0504d','#6a4ce2'][n],zorder=3,edgecolor='white',linewidth=0.3)
for xv,c,lab in [(fE,'#1f5fbf','$f^*_E$'),(fD,'#c0504d','$f^*_{\\rm EDP}$'),(fD2,'#6a4ce2','$f^{*}_{{\\rm ED}^2{\\rm P}}$')]:
    a.axvline(xv,color=c,lw=0.7); a.text(xv+15,1.52,lab,color=c,fontsize=7,rotation=90,va='top')
a.axvline(p['ft'],color=GRAY,lw=0.6,ls=':'); a.text(p['ft']-15,1.52,'$f_t$',color=GRAY,fontsize=7,ha='right',va='top')
a.set_ylim(0.97,1.55); a.set_ylabel('metric / its minimum'); a.set_xlabel('SM clock $f$ [MHz]')
a.legend(frameon=False,loc='upper center',ncol=3,fontsize=6.5,handlelength=1.6,bbox_to_anchor=(0.5,1.2))
a.set_title('(a) energy, EDP and ED$^2$P')
b=ax[1]; Prel=P/P.max(); b.scatter(f,Prel,s=7,color=INK,zorder=3,edgecolor='white',linewidth=0.3)
b.plot(g,tau_model(q,fmax)/tg,color=INK,lw=1.0)
b.axhline(1/(1+x),color='#c0504d',lw=0.7,ls='--'); b.text(f.min()+20,1/(1+x)+0.015,'10% slowdown budget',color='#c0504d',fontsize=6.5)
b.axvline(fE,color='#1f5fbf',lw=0.7); b.axvline(fx,color='#c0504d',lw=0.7)
b.text(fE-15,0.48,'$f^*_E$',color='#1f5fbf',fontsize=7,ha='right'); b.text(fx+15,0.48,'$f_x=f^*_x$',color='#c0504d',fontsize=7)
b.set_ylim(0.4,1.05); b.set_ylabel('throughput / max.'); b.set_xlabel('SM clock $f$ [MHz]')
b.set_title('(b) throughput and slowdown budget, Eq. (14)')
save_panels(fig,A+'/figs_out/fig_metrics'); fig.savefig('/tmp/fig_metrics.png',dpi=250); plt.close(fig)
Eg=Wg*tg; out['sweep']=dict(ft=p['ft'],fE=fE,feq7=float(feq7),fEDP=fD,fEDP_cf=float(fedp_cf),fED2P=fD2,fx=float(fx),
  loss_E=float(1-tau_model(q,fmax)/tau_model(q,np.array([fE]))[0]),saveE=float(1-np.interp(fE,g,Eg)/np.interp(fmax,g,Eg)),
  saveX=float(1-np.interp(fxs,g,Eg)/np.interp(fmax,g,Eg)),m_share=float(q['m']/tau_model(q,np.array([fE]))[0]))
print(json.dumps(out,indent=1))
json.dump(out,open(A+'/numbers_eqfigs.json','w'),indent=1)
