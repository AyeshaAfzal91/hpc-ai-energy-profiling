"""v44 figures: Fig 3a with H200, flatness figure (replaces Table VIII + Fig 5), per-GPU summary panels
(replace Table IX), wide held-out examples, cap panel with group means. Data and fits as in figs.py."""
src=open('/home/claude/work/v66/analysis/_v66_figs.py').read(); exec(src.split('# ---------- Fig 1')[0])
from matplotlib.lines import Line2D
Oj=json.load(open('/home/claude/work/v66/analysis/numbers.json'))
def save(fig,name): fig.savefig(OUT+name+'.pdf'); fig.savefig('/tmp/'+name+'.png',dpi=250); plt.close(fig)
def P_(r): return dict(W0=r.W0,b1=r.b1,a2=r.a2,ft=r.ft)
def Q_(r): return dict(c=r.c,m=r.m)
GN=[g for g in G]
# ---------- Fig 3a: hinge fits, GROMACS PI_large_test + H200 AMBER STMV_NPT
fig,a=plt.subplots(1,1,figsize=(3.5,2.5))
for g in G:
    key=('GROMACS',g,'PI_large_test')
    if key not in S: continue
    k,rm=S[key]; f=k.setting.values.astype(float); W=k.power.values; p=fit_hinge(f,W)
    a.scatter(f,W,s=10,color=COL[g],marker=MK[g],edgecolor='white',linewidth=0.4,zorder=3)
    if len(rm): a.scatter(rm.setting,rm.power,s=12,marker='x',color=GRAY,linewidth=0.7,zorder=3)
    xx=np.linspace(f.min(),f.max(),300); a.plot(xx,W_hinge(p,xx),color=COL[g],lw=1.0,zorder=2)
    a.plot([],[],color=COL[g],lw=1.0,marker=MK[g],ms=3.5,label=f"{g}{' (AMBER)' if g=='H200' else ''} ($f_t$={p['ft']:.0f})")
    a.plot([p['ft']],[W_hinge(p,np.array([p['ft']]))[0]],marker='|',ms=9,mew=1.4,color=INK,zorder=4)
    print('fig3a',g,key[2],'ft',round(p['ft']))
a.set_xlabel('graphics clock $f$ [MHz]'); a.set_ylabel('board power [W]'); a.set_xlim(0,2200)
a.plot([],[],'|',color=INK,ms=7,mew=1.4,label='fitted $f_t$')
a.legend(frameon=False,loc='upper left',fontsize=6.5,handlelength=1.4,borderaxespad=0.1)
save(fig,'fig2')
# ---------- flatness: per-sweep quantities
md=M.reset_index(drop=True); meas,exact,quad,sim=[],[],[],[]
rng3=np.random.default_rng(3)
for _,r in md.iterrows():
    k,rm=S[(r.code,r.gpu,r.bench)]; f=k.setting.values.astype(float); W=k.power.values; P=k.perf.values; E=W/P
    p,q=P_(r),Q_(r); Et=W_hinge(p,f)*tau_model(q,f)
    def c10(Ex):
        x=f[np.argmin(Ex)]
        if 0.9*x<f.min() or 1.1*x>f.max(): return np.nan
        return max(np.interp(0.9*x,f,Ex),np.interp(1.1*x,f,Ex))/Ex.min()-1
    sim.append(np.nanmean([c10(Et*(1+0.01*rng3.standard_normal(len(f)))) for _ in range(300)]))
    fs_=r.fstar
    if 0.9*fs_<f.min() or 1.1*fs_>f.max(): meas.append(np.nan); exact.append(np.nan); quad.append(np.nan); continue
    meas.append(max(np.interp(0.9*fs_,f,E),np.interp(1.1*fs_,f,E))/E.min()-1)
    fm=model_opt(p,q,f.min(),f.max(),grid=np.linspace(f.min(),f.max(),40001)); Em=lambda x: W_hinge(p,x)*tau_model(q,x)
    exact.append(max(Em(0.9*fm),Em(1.1*fm))/Em(fm)-1); quad.append(r.C*0.01)
T=pd.DataFrame(dict(law=quad,model=exact,protocol=sim,measured=meas))*100
print('10% cost medians',T.median().round(2).to_dict(),'n',T.notna().sum().to_dict())
# (a) curves
fig,a=plt.subplots(figsize=(3.5,1.8))
for key,(k,rm) in S.items():
    g=key[1]; f=k.setting.values.astype(float); E=(k.power/k.perf).values; fs_=f[np.argmin(E)]
    a.plot(f/fs_,E/E.min(),color=COL[g],lw=0.5,alpha=0.55)
x=np.linspace(0.6,1.5,100)
for Cv,ls in [(Oj['C']['q1'],'--'),(Oj['C']['q3'],'-')]: a.plot(x,1+Cv*(x-1)**2,color=INK,lw=1.0,ls=ls,label=f'law, $C$={Cv:.1f}')
a.axvspan(0.9,1.1,color='#efefef',zorder=0)
h=[Line2D([],[],color=COL[g],lw=1,label=g) for g in G]
a.legend(handles=h+a.get_legend_handles_labels()[0],frameon=False,ncol=4,loc='upper center',fontsize=6.5,columnspacing=0.8,borderaxespad=0.2,handlelength=1.4,labelspacing=0.2)
a.set_xlim(0.4,1.8); a.set_ylim(0.97,2.1); a.set_yticks([1.0,1.2,1.4,1.6]); a.set_xlabel('$f/f^*_E$ (measured optimum)'); a.set_ylabel('$E/E^*$')
save(fig,'fig_flat_a')
# (b) elasticity to W0 per sweep
fig,a=plt.subplots(figsize=(1.75,1.65))
for i,g in enumerate(G):
    s=md[md.gpu==g].elast; j=np.linspace(-0.15,0.15,len(s)) if len(s)>1 else [0]
    a.scatter(i+np.array(j),s,s=9,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.3,zorder=3)
a.axhline(md.elast.median(),color=INK,lw=0.8,ls='--'); a.text(-0.3,0.395,f'dashed: median {md.elast.median():.2f}',fontsize=6.5,ha='left')
a.set_xticks(range(len(G))); a.set_xticklabels(G,rotation=45,fontsize=6.5); a.set_ylabel(r'$\partial\ln f^*_E/\partial\ln W_0$'); a.set_ylim(0,0.42)
save(fig,'fig_flat_b'); print('elast med %.2f range %.2f-%.2f'%(md.elast.median(),md.elast.min(),md.elast.max()))
# (c) cost of a 10% clock error, four estimates
fig,a=plt.subplots(figsize=(1.25,2.0)); lab=['law\n(12)','model','model+\nprot.','meas.']
for i,c in enumerate(['law','model','protocol','measured']):
    v=T[c].dropna().values; j=np.random.default_rng(1).uniform(-0.17,0.17,len(v))
    a.scatter(i+j,v,s=5,color='#9aa7b8',edgecolor='none',zorder=2); med=np.median(v)
    a.plot([i-0.28,i+0.28],[med,med],color=INK,lw=1.4,zorder=3); a.text(i,med+0.35,f'{med:.1f}',ha='center',fontsize=6.5,zorder=4,bbox=dict(fc='white',ec='none',pad=0.3,alpha=0.8))
a.set_xticks(range(4)); a.set_xticklabels(lab,fontsize=6); a.set_ylabel('energy cost [%]'); a.set_ylim(0,10)
save(fig,'fig_flat_c')
# ---------- per-GPU summary panels (replace Table IX)
def strip(a,i,v,g,off=0,open_=False,sz=8):
    v=np.asarray(v); j=np.linspace(-0.12,0.12,len(v)) if len(v)>1 else np.zeros(1)
    a.scatter(i+off+j,v,s=sz,marker=MK[g],facecolor='white' if open_ else COL[g],edgecolor=COL[g] if open_ else 'white',linewidth=0.6 if open_ else 0.3,zorder=3)
fig,a=plt.subplots(figsize=(1.3,2.0))
for i,g in enumerate(G):
    s=md[md.gpu==g]; strip(a,i,s.fstar,g)
    a.plot([i-0.3,i+0.3],[s.fstar.median()]*2,color=INK,lw=1.3,zorder=4); a.plot([i+0.3],[s.feq5.median()],marker='x',color=INK,ms=4,mew=1.0,zorder=4)
    print('gpu',g,'fstar med',s.fstar.median(),'range',s.fstar.min(),s.fstar.max(),'eq6 med %.0f'%s.feq5.median())
a.set_xticks(range(len(G))); a.set_xticklabels(G,rotation=45,fontsize=6.5); a.set_ylabel('$f^*_E$ [MHz]')
a.legend(handles=[Line2D([],[],color=INK,lw=1.3,label='median = table'),Line2D([],[],marker='x',ls='',color=INK,ms=4,label='Eq. 6')],frameon=False,fontsize=6,loc='upper left',borderaxespad=0.1,handlelength=1.2)
a.set_ylim(900,2050); save(fig,'fig_gpu_b')
fig,a=plt.subplots(figsize=(2.3,1.6))
for i,g in enumerate(G):
    s=md[(md.gpu==g)&md.reg_tab.notna()]
    if not len(s): a.text(i,0.3,'n/a',ha='center',fontsize=6,color=GRAY); continue
    strip(a,i,100*s.reg_tab,g,off=-0.17); strip(a,i,100*s.reg_2pt,g,off=0.17,open_=True)
    for off,v in [(-0.17,s.reg_tab),(0.17,s.reg_2pt)]: a.plot([i+off-0.13,i+off+0.13],[100*v.mean()]*2,color=INK,lw=1.2,zorder=4)
    print('gpu',g,'tab %.2f 2pt %.2f'%(100*s.reg_tab.mean(),100*s.reg_2pt.mean()))
a.set_xticks(range(len(G))); a.set_xticklabels(G,rotation=45,fontsize=6.5); a.set_ylabel('LOWO overhead [%]'); a.set_ylim(-0.3,9.5)
a.legend(handles=[Line2D([],[],marker='o',ls='',mfc='0.4',mec='white',ms=3.5,label='table'),Line2D([],[],marker='o',ls='',mfc='white',mec='0.4',ms=3.5,label='two-point'),Line2D([],[],color=INK,lw=1.2,label='mean')],frameon=False,fontsize=6,loc='upper left',ncol=3,borderaxespad=0.1,handlelength=1.0,columnspacing=0.6,handletextpad=0.3)
save(fig,'fig_gpu_c')
fig,a=plt.subplots(figsize=(1.25,2.0))
for i,g in enumerate(G):
    s=md[md.gpu==g]; strip(a,i,100*s.save_E,g); a.plot([i-0.3,i+0.3],[100*s.save_E.median()]*2,color=INK,lw=1.3,zorder=4)
    print('gpu',g,'save med %.1f'%(100*s.save_E.median()))
a.set_xticks(range(len(G))); a.set_xticklabels(G,rotation=45,fontsize=6.5); a.set_ylabel('saving vs. highest clock [%]'); a.set_ylim(0,52)
a.legend(handles=[Line2D([],[],color=INK,lw=1.3,label='median')],frameon=False,fontsize=6,loc='upper left',borderaxespad=0.1,handlelength=1.2)
save(fig,'fig_gpu_d')
# ---------- held-out examples, one row
KEYS=[('GROMACS',g,'PI_large_test') for g in G if ('GROMACS',g,'PI_large_test') in S]
fig,ax=plt.subplots(1,6,figsize=(7.1,1.45),gridspec_kw=dict(wspace=0.35))
for a,key in zip(ax.flat,KEYS):
    code,g,bench=key; k,rm=S[key]; f=k.setting.values.astype(float); W=k.power.values; P_=k.perf.values; E=W/P_
    row=M[(M.code==code)&(M.gpu==g)&(M.bench==bench)].iloc[0]; fs_=row.fstar
    mask=np.abs(f-fs_)>0.2*fs_
    if (f[mask]<fs_).sum()<3 or (f[mask]>fs_).sum()<3: mask=np.ones(len(f),bool)
    ph=fit_hinge(f[mask],W[mask]); qh=fit_perf(f[mask],P_[mask])
    xx=np.linspace(f.min(),f.max(),400); Em=W_hinge(ph,xx)*tau_model(qh,xx); fh=xx[np.argmin(Em)]
    if not mask.all(): a.axvspan(0.8*fs_,1.2*fs_,color='#efefef',zorder=0)
    a.scatter(f[mask],E[mask]/E.min(),s=9,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,zorder=3)
    a.scatter(f[~mask],E[~mask]/E.min(),s=9,marker=MK[g],facecolor='white',edgecolor=COL[g],linewidth=0.7,zorder=3)
    a.plot(xx,Em/E.min(),color=INK,lw=0.9,zorder=2)
    a.axvline(fh,color=INK,lw=0.6,ls='--',ymax=0.62); a.axvline(fs_,color=GRAY,lw=0.6,ls=':',ymax=0.62)
    Ef=np.interp(fh,f,E)/E.min()-1
    a.set_title(f"{g}{' (AMBER)' if code=='AMBER' else ''}: {100*Ef:.1f}%"+('' if not mask.all() else ' (in-s.)'),fontsize=6.5,pad=2); a.tick_params(labelsize=6.5)
    a.set_ylim(0.95,2.05); a.set_yticks([1.0,1.2,1.4,1.6]); a.set_xlabel('$f$ [MHz]',labelpad=1)
    if a is ax[0]: a.set_ylabel('$E/E^*$')
ax[0].legend(handles=[Line2D([],[],marker='o',ls='',mfc='white',mec='0.3',ms=3.2,label='held out'),
                      Line2D([],[],color=INK,lw=0.6,ls='--',label='predicted'),
                      Line2D([],[],color=GRAY,lw=0.6,ls=':',label='measured')],
             frameon=False,fontsize=6,loc='upper center',handlelength=1.3,borderaxespad=0.1,labelspacing=0.1,handletextpad=0.3)
save(fig,'fig8w')
# ---------- caps (a) with group means
fig,a=plt.subplots(figsize=(1.95,1.75))
for g in G:
    s=C[(C.gpu==g)]; md_=s[s.code!='FIRESTARTER']; fs_=s[s.code=='FIRESTARTER']
    a.scatter(md_.Wstar/md_.capmin,md_.ratio,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=g)
    a.scatter(fs_.Wstar/fs_.capmin,fs_.ratio,s=50,marker='*',color=COL[g],edgecolor=INK,linewidth=0.4)
u=C[C.Wstar<C.capmin]; r=C[(C.Wstar>=C.capmin)&(C.code!='FIRESTARTER')]
a.axvline(1,color=GRAY,lw=0.7,ls='--')
a.text(0.96,1.74,f'unreach.\n{len(u)} wkl.\nmean\n+{100*(u.ratio.mean()-1):.1f}%',fontsize=6,color=GRAY,ha='right',va='top')
a.text(1.05,1.74,f'reachable (MD)\n{len(r)} wkl., mean +{100*(r.ratio.mean()-1):.1f}%',fontsize=6,color=GRAY,va='top')
a.set_xlabel('$W(f^*_E)$ / lowest cap applied'); a.set_ylabel(r'$E^*_{\rm cap}/E^*_{\rm clock}$'); a.set_ylim(0.97,1.75); a.set_yticks([1.0,1.1,1.2,1.3,1.4]); a.set_xlim(0.15,None)
a.legend(frameon=False,loc='center right',handletextpad=0.1,borderaxespad=0,labelspacing=0.2,fontsize=6)
save(fig,'fig6_a')
print('ok')
