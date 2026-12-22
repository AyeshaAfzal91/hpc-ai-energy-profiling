"""Fig. 2: measured counterparts of Fig. 1 for one benchmark per GPU (GROMACS PI_large_test): (a) board power with Eq. (1),
(b) throughput with Eq. (3), (c) power and performance sensitivities, Eq. (4), (d) energy against f/f_t with the optimum.
Only points kept by the filters (Sec. IV) are drawn. Usage: python fig_measured.py <figdir>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(os.path.dirname(os.path.abspath(__file__)))
from core import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.lines
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','TeX Gyre Termes'],'mathtext.fontset':'stix','font.size':7.5,'axes.labelsize':7.5,
 'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.2,'axes.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
 'grid.color':'#e6e6e6','grid.linewidth':0.4,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,'axes.edgecolor':'#666666'})
G=['A40','A100','H100','H200','B300','MI300X']; COL=dict(zip(G,['#257de0','#f47230','#00b894','#f2a600','#6a4ce2','#b5179e'])); MK=dict(zip(G,['o','s','^','D','P','v']))
INK='#191919'
d=load(); fr=d[d['mode']=='frequency']; S={k:clean(s) for k,s in fr.groupby(['code','gpu','bench'])}
FIG=[plt.subplots(figsize=(1.72,1.6)) for _ in range(4)]; ax=[a for _,a in FIG]
OUT={}
for g in G:
    k,_=S[('GROMACS',g,'PI_large_test')]; f=k.setting.values.astype(float); W=k.power.values; P=k.perf.values
    p=fit_hinge(f,W); q=fit_perf(f,P); x=np.linspace(f.min(),f.max(),400); c=COL[g]
    a=ax[0]; a.scatter(f,W,s=7,color=c,marker=MK[g],edgecolor='white',linewidth=0.3,zorder=3); a.plot(x,W_hinge(p,x),color=c,lw=0.9)
    a.plot([p['ft']],[W_hinge(p,np.array([p['ft']]))[0]],'|',ms=7,mew=1.2,color=INK,zorder=4)
    Pm=1/tau_model(q,f.max()); b=ax[1]; b.scatter(f,P/Pm,s=7,color=c,marker=MK[g],edgecolor='white',linewidth=0.3,zorder=3); b.plot(x,1/tau_model(q,x)/Pm,color=c,lw=0.9)
    # sensitivities: model curves; markers: measured central differences over two sweep steps
    eW=x*(p['b1']+2*p['a2']*np.clip(x-p['ft'],0,None))/W_hinge(p,x); eP=(q['c']/x)/tau_model(q,x); r=x/p['ft']
    e=ax[2]; e.plot(r,eW,color=c,lw=0.9); e.plot(r,eP,color=c,lw=0.9,ls='--')
    fe,E=energy_curve(k); E=np.asarray(E); fe=np.asarray(fe,dtype=float); fopt=fe[np.argmin(E)]
    i=np.argmin(np.abs(x-fopt)); e.plot(r[i],eW[i],marker=MK[g],ms=3.5,color=c,mec='white',mew=0.3,zorder=4)
    h=ax[3]; Em=W_hinge(p,x)*tau_model(q,x); h.scatter(fe/p['ft'],E/E.min(),s=7,color=c,marker=MK[g],edgecolor='white',linewidth=0.3,zorder=3)
    h.plot(r,Em/Em.min(),color=c,lw=0.9)
    a.plot([],[],color=c,marker=MK[g],ms=3,lw=0.9,label=g)
    OUT[g]=dict(ft=p['ft'],fopt=float(fopt),ratio=float(fopt/p['ft']),r2=q['r2'])
ax[0].set_xlabel('graphics clock $f$ [MHz]'); ax[0].set_ylabel('board power [W]')
ax[1].set_xlabel('graphics clock $f$ [MHz]'); ax[1].set_ylabel('throughput / model at $f_{\\max}$')
ax[2].set_xlabel('$f/f_t$'); ax[2].set_ylabel(r'elasticity $\varepsilon$'); ax[2].set_ylim(0,2.6)
ax[2].axvline(1,color='#999999',ls=':',lw=0.7)
ax[3].set_xlabel('$f/f_t$'); ax[3].set_ylabel(r'$E/E^*$'); ax[3].set_ylim(0.97,1.8)
ax[3].axvline(1,color='#999999',ls=':',lw=0.7); H,L=ax[0].get_legend_handles_labels(); B=matplotlib.lines.Line2D([],[],lw=0,marker=None)
# GPU legend in panel (a) (v66, restored at the authors' request); bar: fitted f_t
H.append(matplotlib.lines.Line2D([],[],ls='',marker='|',ms=6,mew=1.2,color=INK,label='$f_t$'))
ax[0].legend(handles=H,frameon=False,loc='upper left',ncol=2,fontsize=6,handlelength=1.2,handletextpad=0.3,columnspacing=0.5,labelspacing=0.15,borderaxespad=0.1)
HC=[matplotlib.lines.Line2D([],[],color='#777777',lw=0.9,label=r'$\varepsilon_W$'),matplotlib.lines.Line2D([],[],color='#777777',lw=0.9,ls='--',label=r'$\varepsilon_P$')]
ax[2].legend(handles=HC,frameon=False,loc='upper left',ncol=1,fontsize=6,handlelength=1.4,labelspacing=0.1,borderaxespad=0.1)
for (fg,_),nm in zip(FIG,'abcd'):
    fg.savefig(os.path.join(sys.argv[1],f'fig_measured_{nm}.pdf')); fg.savefig(f'/tmp/fig_measured_{nm}.png',dpi=200); plt.close(fg)
json.dump(OUT,open('numbers_fig_measured.json','w'),indent=1); print(json.dumps(OUT,indent=0))
