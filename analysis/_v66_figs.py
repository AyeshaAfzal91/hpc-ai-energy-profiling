import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from subcap import bottom_subcaptions, save_panels
import sys, json; sys.path.insert(0,'/home/claude/work/v66/analysis')
from core import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','TeX Gyre Termes'],'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.4,'lines.linewidth':1.2,
 'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,'axes.edgecolor':'#666666','text.color':'#191919','axes.labelcolor':'#191919'})
G=['A40','A100','H100','H200','B300','MI300X']; COL=dict(zip(G,['#257de0','#f47230','#00b894','#f2a600','#6a4ce2','#b5179e'])); MK=dict(zip(G,['o','s','^','D','P','v']))
GRAY='#666666'; INK='#191919'
OUT='/home/claude/work/v66/analysis/figs_out/'
d=load(); fr=d[d['mode']=='frequency']; R=pd.read_csv('/home/claude/work/v66/analysis/results.csv'); C=pd.read_csv('/home/claude/work/v66/analysis/caps.csv')
pr=pd.read_csv('/home/claude/work/v66/analysis/prior.csv'); pr=pr[pr['var']=='ms3W0lo']
S={k:clean(s) for k,s in fr.groupby(['code','gpu','bench'])}
M=R[R.code!='FIRESTARTER']
REP={g:('AMBER',g,'STMV_NPT') for g in ['A40','A100','H100','H200']}; REP['B300']=('GROMACS','B300','PI_large_test'); REP['MI300X']=('GROMACS','MI300X','stmv_pme_nvt')
CIs=pd.read_csv('/home/claude/work/v66/analysis/ci_sweeps.csv')[['code','gpu','bench','fho_lo','fho_hi']]
# ---------- Fig 1
fig,ax=plt.subplots(1,3,figsize=(7.16,2.05),gridspec_kw=dict(wspace=0.38))
key=('GROMACS','H100','stmv_pme_nvt'); k,rm=S[key]; row=R[(R.code==key[0])&(R.gpu==key[1])&(R.bench==key[2])].iloc[0]
f=k.setting.values.astype(float); E=(k.power/k.perf).values; En=E/E.min()
a=ax[0]; a.plot(f,En,'-',color=GRAY,lw=0.9,zorder=1); a.scatter(f,En,s=9,color=GRAY,zorder=2,edgecolor='white',linewidth=0.4)
fp=pr[(pr.code==key[0])&(pr.gpu==key[1])&(pr.bench==key[2])].fp.iloc[0]
picks=[('CPU-derived formula',fp,'#ec4647','v'),('Eq. (5)',row.feq5,'#9a9a9a','s'),('full model',row.fmodel,INK,'o'),('default',f.max(),'#6a4ce2','D')]
for lab,x,c,m in picks:
    y=interp_E(f,E,x)/E.min(); a.scatter([np.clip(x,f.min(),f.max())],[y],s=34,marker=m,color=c,edgecolor='white',linewidth=0.8,zorder=3,label=lab)
a.set_xlabel('graphics clock $f$ [MHz]'); a.set_ylabel('energy / measured minimum'); a.set_title('(a) GROMACS stmv, H100',fontsize=7.5)
a.legend(frameon=False,loc='upper center',handletextpad=0.2,borderaxespad=0.1)
a=ax[1]
series=[('CPU formula',pr.reg.dropna().values,'#ec4647','-'),('default',R.reg_def.values,'#6a4ce2','-'),('$f=f_t$',R.reg_ft.values,'#9a9a9a',':'),
 ('Eq. (5), HO',M.reg_ho_eq5.dropna().values,'#9a9a9a','-'),('full model, HO',M.reg_ho_model.dropna().values,INK,'-'),('two-point',M.reg_2pt.values,INK,'--'),('table',M.reg_tab.values,INK,':')]
for lab,x,c,ls in series:
    x=np.sort(np.maximum(100*x,1e-2)); a.step(x,np.arange(1,len(x)+1)/len(x),where='post',color=c,ls=ls,lw=1.2,label=lab)
a.set_xscale('log'); a.set_xlim(0.03,200); a.set_xlabel('energy overhead vs. measured optimum [%]'); a.set_ylabel('fraction of sweeps')
a.set_title('(b) energy overhead distribution',fontsize=7.5); a.set_ylim(0,1.72); a.set_yticks([0,.25,.5,.75,1]); a.legend(frameon=False,loc='upper center',ncol=2,handlelength=1.5,columnspacing=0.6,borderaxespad=0.0,fontsize=7)
a=ax[2]; h=M.dropna(subset=['fho'])
for g in G:
    s=h[h.gpu==g].merge(CIs,on=['code','gpu','bench'],how='left')
    if not len(s): continue
    a.errorbar(s.fho,s.fstar,xerr=[np.clip(s.fho-s.fho_lo,0,None),np.clip(s.fho_hi-s.fho,0,None)],fmt='none',ecolor=COL[g],elinewidth=0.5,alpha=0.6,zorder=1)
    a.scatter(s.fho,s.fstar,s=14,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=g,zorder=2)
lim=[950,1520]; a.plot(lim,lim,color=INK,lw=0.7); a.plot(lim,[lim[0]+75,lim[1]+75],color=GRAY,lw=0.6,ls=':'); a.plot(lim,[lim[0]-75,lim[1]-75],color=GRAY,lw=0.6,ls=':')
a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel('predicted $f^*_E$, held-out fit [MHz]'); a.set_ylabel('measured $f^*_E$ [MHz]')
a.set_title('(c) out-of-sample prediction',fontsize=7.5); a.legend(frameon=False,loc='upper left',ncol=2,handletextpad=0.1,borderaxespad=0.1,columnspacing=0.4,fontsize=6.5)
save_panels(fig, OUT+'fig1'); plt.close(fig)
# ---------- Fig 2: hinge fits, one benchmark on all GPUs that ran it
fig,a=plt.subplots(1,1,figsize=(3.5,2.5))
for g in G:
    key=('GROMACS',g,'PI_large_test')
    if key not in S: continue
    k,rm=S[key]; f=k.setting.values.astype(float); W=k.power.values; p=fit_hinge(f,W)
    a.scatter(f,W,s=10,color=COL[g],marker=MK[g],edgecolor='white',linewidth=0.4,zorder=3)
    if len(rm): a.scatter(rm.setting,rm.power,s=12,marker='x',color=GRAY,linewidth=0.7,zorder=3)
    xx=np.linspace(f.min(),f.max(),300); a.plot(xx,W_hinge(p,xx),color=COL[g],lw=1.0,zorder=2)
    a.plot([],[],color=COL[g],lw=1.0,marker=MK[g],ms=3.5,label=f"{g} ($f_t$={p['ft']:.0f})")
    a.plot([p['ft']],[W_hinge(p,np.array([p['ft']]))[0]],marker='|',ms=9,mew=1.4,color=INK,zorder=4)
a.set_xlabel('graphics clock $f$ [MHz]'); a.set_ylabel('board power [W]'); a.set_xlim(0,2200)
a.scatter([],[],marker='x',color=GRAY,s=12,linewidth=0.7,label='removed by filters'); a.plot([],[],'|',color=INK,ms=7,mew=1.4,label='fitted $f_t$')
a.legend(frameon=False,loc='upper left',fontsize=6.5,handlelength=1.4,borderaxespad=0.1)
bottom_subcaptions(fig); fig.savefig(OUT+'fig2.pdf'); fig.savefig('/tmp/fig2_chk.png',dpi=250); plt.close(fig)
# ---------- Fig 3: curvature + Lambda
fig,ax=plt.subplots(1,2,figsize=(3.5,1.75),gridspec_kw=dict(wspace=0.45))
a=ax[0]; Oj=json.load(open('/home/claude/work/v66/analysis/numbers.json'))
for g in G:
    s=M[M.gpu==g]
    if len(s)<3: continue
    a.scatter(s.b1,1e3*s.a2,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=f"{g}, r={Oj['gpu'][g]['r']:.2f}")
    xx=np.linspace(0,s.b1.max()*1.05,10); cg=Oj['gpu'][g]; a.plot(xx,1e3*(cg['a0']+cg['kappa']*xx),color=COL[g],lw=0.8)
a.set_xlabel('floor slope $b_1$ [W/MHz]'); a.set_ylabel('curvature $a_2$ [mW/MHz$^2$]'); a.set_xlim(0,None); a.set_ylim(0,None)
a.legend(frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,fontsize=6,handletextpad=0.05,borderaxespad=0.1,labelspacing=0.15,columnspacing=0.6); a.set_title('(a) curvature vs. activity',fontsize=7.5)
a=ax[1]
for g in G:
    s=M[M.gpu==g]; a.scatter(s.Lam,s.fstar/s.ft,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=g)
L=np.logspace(-2.3,2.2,200); a.plot(L[L<1],np.sqrt(L[L<1]),color=INK,lw=0.9); a.axvline(1,color=GRAY,lw=0.6,ls=':'); a.axhline(1,color=GRAY,lw=0.6,ls=':')
a.axvspan(5e-3,1,color='#efefef',zorder=0); a.text(0.012,1.55,'memory\nregime',fontsize=7,color=GRAY); a.text(0.03,0.32,r'$\sqrt{\Lambda}$',fontsize=7)
a.set_xscale('log'); a.set_xlim(5e-3,150); a.set_ylim(0,1.8); a.set_xlabel(r'$\Lambda=W_0 f_s/(b_1 f_t^2)$'); a.set_ylabel('measured $f^*_E/f_t$')
a.legend(frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=6,ncol=3,handletextpad=0.05,borderaxespad=0.1,labelspacing=0.15,columnspacing=0.5); a.set_title('(b) memory parameter',fontsize=7.5)
save_panels(fig, OUT+'fig3'); plt.close(fig)
# ---------- Fig 4: clamp law theory, H100-like constants
cg=Oj['gpu']['H100']; ft=cg['ft_med']; W0=cg['W0_med']; b1=float(M[M.gpu=='H100'].b1.median()); a2=cg['ratio_med']*b1
Wf=lambda x: W0+b1*x+a2*np.clip(x-ft,0,None)**2
fig,a=plt.subplots(figsize=(3.5,1.55))
fsr=np.logspace(-1.5,1.5,60); xg=np.linspace(50,3000,30001)
for n,c in [(0,INK),(1,'#6a4ce2')]:
    for fB,ls in [(345,'-'),(1500,'--')]:
        ys=[];yb=[]
        for r_ in fsr:
            fsv=r_*ft; tau=lambda x:1/x+(1/fsv)*np.maximum(1,fB/x)
            yb.append(xg[np.argmin(Wf(xg)*tau(xg)**(n+1))])
            fcb=xg[np.argmin(Wf(xg)/xg**(n+1))]; fm=xg[np.argmin(Wf(xg)*(1/xg+1/fsv)**(n+1))]
            ys.append(min(fcb,max(fB,fm)))
        a.plot(fsr,ys,color=c,ls=ls,lw=1.1,label=f"{'energy' if n==0 else 'EDP'}, $f_B$={fB} MHz")
        a.scatter(fsr[::6],np.array(yb)[::6],s=7,color=c,zorder=3,edgecolor='white',linewidth=0.3)
a.axhline(ft,color=GRAY,lw=0.6,ls=':'); a.text(0.035,ft+30,'$f_t$',fontsize=7,color=GRAY)
a.set_xscale('log'); a.set_xlabel('memory sensitivity $f_s/f_t$'); a.set_ylabel('optimal clock [MHz]')
a.set_ylim(0,1600); a.set_xlim(fsr.min(),fsr.max()); a.legend(frameon=False,loc='lower right',ncol=1,handlelength=1.6,borderaxespad=0.1,labelspacing=0.2)
bottom_subcaptions(fig); fig.savefig(OUT+'fig4.pdf'); plt.close(fig)
# ---------- Fig 5: flatness
fig,a=plt.subplots(figsize=(3.5,1.7))
for key,(k,rm) in S.items():
    g=key[1]; f=k.setting.values.astype(float); E=(k.power/k.perf).values; fs_=f[np.argmin(E)]
    a.plot(f/fs_,E/E.min(),color=COL[g],lw=0.5,alpha=0.55)
x=np.linspace(0.6,1.5,100)
for Cv,ls in [(Oj['C']['q1'],'--'),(Oj['C']['q3'],'-')]: a.plot(x,1+Cv*(x-1)**2,color=INK,lw=1.0,ls=ls,label=f'$1+C(\\delta f/f^*)^2$, C={Cv:.1f}')
a.axvspan(0.9,1.1,color='#efefef',zorder=0)
from matplotlib.lines import Line2D
h=[Line2D([],[],color=COL[g],lw=1,label=g) for g in G]
a.legend(handles=h+a.get_legend_handles_labels()[0],frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.0),fontsize=7,columnspacing=0.8,borderaxespad=0.1)
a.set_xlim(0.4,1.8); a.set_ylim(0.97,1.75); a.set_yticks([1.0,1.2,1.4,1.6]); a.set_xlabel('$f/f^*_E$ (measured optimum)'); a.set_ylabel('$E/E^*$')
bottom_subcaptions(fig); fig.savefig(OUT+'fig5.pdf'); plt.close(fig)
# ---------- Fig 6: caps
fig,ax=plt.subplots(1,2,figsize=(3.5,1.75),gridspec_kw=dict(wspace=0.45,width_ratios=[1.25,1]))
a=ax[0]
for g in G:
    s=C[(C.gpu==g)]; md_=s[s.code!='FIRESTARTER']; fs_=s[s.code=='FIRESTARTER']
    a.scatter(md_.Wstar/md_.capmin,md_.ratio,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=g)
    a.scatter(fs_.Wstar/fs_.capmin,fs_.ratio,s=50,marker='*',color=COL[g],edgecolor=INK,linewidth=0.4)
a.axvline(1,color=GRAY,lw=0.7,ls='--'); a.text(0.97,1.555,'unreachable',fontsize=6.8,color=GRAY,ha='right',va='top',clip_on=False); a.text(1.05,1.555,'reachable',fontsize=7,color=GRAY,va='top')
a.set_xlabel('$W(f^*_E)$ / lowest cap applied'); a.set_ylabel(r'$E^*_{\rm cap}/E^*_{\rm clock}$'); a.set_ylim(0.97,1.56); a.set_yticks([1.0,1.1,1.2,1.3,1.4,1.5]); a.set_xlim(0.15,None)
a.legend(frameon=False,loc='upper right',bbox_to_anchor=(1.03,0.94),handletextpad=0.1,borderaxespad=0,labelspacing=0.25,fontsize=7); a.set_title('(a) best cap vs. best clock',fontsize=7.5)
a=ax[1]
for i,g in enumerate(G):
    s=M[M.gpu==g]; j=np.linspace(-0.08,0.08,len(s))
    a.scatter(i-0.17+j,s.fstar/s.fstar.median(),s=7,color=GRAY,edgecolor='white',linewidth=0.3)
    a.scatter(i+0.17+j,s.Wstar/s.Wstar.median(),s=9,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.3)
a.set_xticks(range(len(G))); a.set_xticklabels(G,rotation=45,fontsize=6.5); a.set_ylabel('optimum / GPU median'); a.set_title('(b) gray: $f^*_E$; color: $W(f^*_E)$',fontsize=7.5)
save_panels(fig, OUT+'fig6'); plt.close(fig)
# ---------- Fig 8: measured energy vs. held-out model, GROMACS PI_large_test on every GPU that ran it
from matplotlib.lines import Line2D
GP=[g for g in G if ('GROMACS',g,'PI_large_test') in S]
fig,ax=plt.subplots(2,3,figsize=(3.5,2.8),gridspec_kw=dict(hspace=0.85,wspace=0.45))
for a,g in zip(ax.flat,GP):
    key=('GROMACS',g,'PI_large_test'); k,rm=S[key]; f=k.setting.values.astype(float); W=k.power.values; P=k.perf.values; E=W/P
    row=M[(M.code=='GROMACS')&(M.gpu==g)&(M.bench=='PI_large_test')].iloc[0]; fs_=row.fstar
    mask=np.abs(f-fs_)>0.2*fs_
    if (f[mask]<fs_).sum()<3 or (f[mask]>fs_).sum()<3: mask=np.ones(len(f),bool)
    ph=fit_hinge(f[mask],W[mask]); qh=fit_perf(f[mask],P[mask])
    xx=np.linspace(f.min(),f.max(),400); Em=W_hinge(ph,xx)*tau_model(qh,xx); fh=xx[np.argmin(Em)]
    if not mask.all(): a.axvspan(0.8*fs_,1.2*fs_,color='#efefef',zorder=0)
    a.scatter(f[mask],E[mask]/E.min(),s=9,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,zorder=3)
    a.scatter(f[~mask],E[~mask]/E.min(),s=9,marker=MK[g],facecolor='white',edgecolor=COL[g],linewidth=0.7,zorder=3)
    a.plot(xx,Em/E.min(),color=INK,lw=0.9,zorder=2)
    a.axvline(fh,color=INK,lw=0.6,ls='--'); a.axvline(fs_,color=GRAY,lw=0.6,ls=':')
    Ef=np.interp(fh,f,E)/E.min()-1
    a.set_title(f"{g}: {100*Ef:.1f}%"+('' if not mask.all() else ' (in-s.)'),fontsize=7); a.tick_params(labelsize=6.5)
    a.set_ylim(0.95,1.65); a.set_xlabel('$f$ [MHz]',labelpad=1)
    if a in (ax[0,0],ax[1,0]): a.set_ylabel('$E/E^*$')
la=ax.flat[len(GP)]; la.axis('off')
la.legend(handles=[Line2D([],[],marker='o',ls='',color='0.3',ms=3.5,label='fitted'),
                   Line2D([],[],marker='o',ls='',mfc='white',mec='0.3',ms=3.5,label='held out'),
                   Line2D([],[],color=INK,lw=0.9,label='model'),
                   Line2D([],[],color=INK,lw=0.6,ls='--',label='predicted $f^*_E$'),
                   Line2D([],[],color=GRAY,lw=0.6,ls=':',label='measured $f^*_E$')],
          frameon=False,fontsize=6.5,loc='center',handlelength=1.6)
for a in ax.flat[len(GP)+1:]: a.axis('off')
bottom_subcaptions(fig); fig.savefig(OUT+'fig8.pdf'); plt.close(fig)
print('ok')
