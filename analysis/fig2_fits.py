"""Fig. 2: measured board power and Eq. (1) for one benchmark per GPU (GROMACS PI_large_test).
Only the points kept by the filters (Sec. IV) are drawn. Usage: python fig2_fits.py <figdir>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','TeX Gyre Termes'],'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
 'grid.color':'#e6e6e6','grid.linewidth':0.4,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,'axes.edgecolor':'#666666'})
G=['A40','A100','H100','H200','B300','MI300X']; COL=dict(zip(G,['#257de0','#f47230','#00b894','#f2a600','#6a4ce2','#b5179e'])); MK=dict(zip(G,['o','s','^','D','P','v']))
INK='#191919'
os.chdir(os.path.dirname(os.path.abspath(__file__)))
d=load(); fr=d[d['mode']=='frequency']; S={k:clean(s) for k,s in fr.groupby(['code','gpu','bench'])}
fig,a=plt.subplots(1,1,figsize=(3.5,2.5))
for g in G:
    key=('GROMACS',g,'PI_large_test')
    if key not in S: continue
    k,rm=S[key]; f=k.setting.values.astype(float); W=k.power.values; p=fit_hinge(f,W)
    a.scatter(f,W,s=10,color=COL[g],marker=MK[g],edgecolor='white',linewidth=0.4,zorder=3)
    xx=np.linspace(f.min(),f.max(),300); a.plot(xx,W_hinge(p,xx),color=COL[g],lw=1.0,zorder=2)
    a.plot([],[],color=COL[g],lw=1.0,marker=MK[g],ms=3.5,label=f"{g} ($f_t$={p['ft']:.0f})")
    a.plot([p['ft']],[W_hinge(p,np.array([p['ft']]))[0]],marker='|',ms=9,mew=1.4,color=INK,zorder=4)
    print(g,key[2],'ft',round(p['ft']),'removed',len(rm))
a.set_xlabel('graphics clock $f$ [MHz]'); a.set_ylabel('board power [W]'); a.set_xlim(0,2200)
a.plot([],[],'|',color=INK,ms=7,mew=1.4,label='fitted $f_t$')
a.legend(frameon=False,loc='upper left',fontsize=6.5,handlelength=1.4,borderaxespad=0.1)
fig.savefig(os.path.join(sys.argv[1],'fig2.pdf')); fig.savefig('/tmp/fig2_new.png',dpi=200); plt.close(fig)
