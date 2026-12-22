"""v41 figure updates: legends inside the axes, H200 (AMBER STMV_NPT) in the held-out energy figure,
panels resized for merged figures. Data and fits as in figs.py."""
import os
src=open('/home/claude/work/v66/analysis/_v66_figs.py').read(); exec(src.split('# ---------- Fig 1')[0])
from matplotlib.lines import Line2D
Oj=json.load(open('/home/claude/work/v66/analysis/numbers.json'))
def save(fig,name): fig.savefig(OUT+name+'.pdf'); fig.savefig('/tmp/'+name+'.png',dpi=250); plt.close(fig)
# ---- curvature vs activity (merged figure, panel a)
fig,a=plt.subplots(figsize=(2.3,1.8))
for g in G:
    s=M[M.gpu==g]
    if len(s)<3: continue
    a.scatter(s.b1,1e3*s.a2,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=f"{g}, $r$={Oj['gpu'][g]['r']:.2f}")
    xx=np.linspace(0,s.b1.max()*1.05,10); cg=Oj['gpu'][g]; a.plot(xx,1e3*(cg['a0']+cg['kappa']*xx),color=COL[g],lw=0.8)
a.set_xlabel('floor slope $b_1$ [W/MHz]'); a.set_ylabel('curvature $a_2$ [mW/MHz$^2$]'); a.set_xlim(0,None); a.set_ylim(0,None)
a.legend(frameon=False,loc='upper left',fontsize=6,handletextpad=0.05,borderaxespad=0.2,labelspacing=0.15)
save(fig,'fig_curv')
# ---- Lambda boundary (merged figure, panel a)
fig,a=plt.subplots(figsize=(1.8,1.75))
for g in G:
    s=M[M.gpu==g]; a.scatter(s.Lam,s.fstar/s.ft,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=g)
L=np.logspace(-2.3,2.2,200); a.plot(L[L<1],np.sqrt(L[L<1]),color=INK,lw=0.9); a.axvline(1,color=GRAY,lw=0.6,ls=':'); a.axhline(1,color=GRAY,lw=0.6,ls=':')
a.axvspan(5e-3,1,color='#efefef',zorder=0); a.text(0.008,2.6,'memory\nregime',fontsize=6.5,color=GRAY,va='top'); a.text(0.03,0.32,r'$\sqrt{\Lambda}$',fontsize=7)
a.set_xscale('log'); a.set_xlim(5e-3,150); a.set_ylim(0,2.7); a.set_yticks([0,0.5,1,1.5])
a.set_xlabel(r'$\Lambda=W_0 f_s/(b_1 f_t^2)$'); a.set_ylabel('measured $f^*_E/f_t$')
a.legend(frameon=False,loc='upper right',fontsize=6,ncol=2,handletextpad=0.05,borderaxespad=0.15,labelspacing=0.15,columnspacing=0.4)
save(fig,'fig_lambda')
# ---- flatness, legend inside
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
save(fig,'fig5')
# ---- best cap: predicted vs measured penalty (Hopper, caps from 200 W)
P=pd.read_csv('/home/claude/work/v66/analysis/caps_hopper_200_all.csv'); u=P[~P.reach].copy(); u['dp']=100*(u.pred-1); u['dm']=100*(u.meas-1)
fig,a=plt.subplots(figsize=(1.85,1.75)); lim=[-4,28]; a.plot(lim,lim,color=GRAY,lw=0.7,ls='--',zorder=1)
for (g,c),s in u.groupby(['gpu','code']):
    a.scatter(s.dp,s.dm,color=COL[g],marker='o' if c=='AMBER' else 's',s=12,edgecolor='white',linewidth=0.4,label=f'{g} {c}',zorder=3)
r_=np.corrcoef(u.dp,u.dm)[0,1]; sl=np.polyfit(u.dp,u.dm,1)[0]
a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel('predicted penalty [%]'); a.set_ylabel('measured penalty [%]')
a.text(27,-2.5,f'$r$={r_:.2f}, slope {sl:.1f}\n{len(u)} workloads',ha='right',va='bottom',fontsize=6.5)
a.legend(frameon=False,loc='upper left',fontsize=6,handletextpad=0.1,borderaxespad=0.2,labelspacing=0.2)
save(fig,'fig_capspred'); print('capspred r',round(r_,3),'slope',round(sl,2),'n',len(u))
# ---- held-out energy fits: one benchmark per GPU (GROMACS PI_large_test; H200: AMBER STMV_NPT, no GROMACS sweep)
KEYS=[('GROMACS',g,'PI_large_test') for g in G if ('GROMACS',g,'PI_large_test') in S]; KEYS.insert(3,('AMBER','H200','STMV_NPT'))
fig,ax=plt.subplots(2,3,figsize=(3.5,2.75),gridspec_kw=dict(hspace=0.75,wspace=0.45))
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
    if a in (ax[0,0],ax[1,0]): a.set_ylabel('$E/E^*$')
    print(key,'held-out' if not mask.all() else 'in-sample','overhead %.2f'%(100*Ef),'fhat %.0f fstar %.0f'%(fh,fs_))
ax[0,0].legend(handles=[Line2D([],[],marker='o',ls='',mfc='white',mec='0.3',ms=3.2,label='held out'),
                        Line2D([],[],color=INK,lw=0.6,ls='--',label='predicted'),
                        Line2D([],[],color=GRAY,lw=0.6,ls=':',label='measured')],
               frameon=False,fontsize=6,loc='upper center',handlelength=1.3,borderaxespad=0.1,labelspacing=0.1,handletextpad=0.3)
save(fig,'fig8')
print('ok')
