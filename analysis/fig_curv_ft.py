"""Fig. 3a/b: curvature against activity (MD: markers, FIRESTARTER: stars) and transition frequency per sweep,
including FIRESTARTER and the Pi solver on the L4 and L40. Usage: python fig_curv_ft.py <figdir>"""
import sys, os, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','TeX Gyre Termes'],'mathtext.fontset':'stix','font.size':7.5,'axes.labelsize':7.5,
 'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6,'axes.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
 'grid.color':'#e6e6e6','grid.linewidth':0.4,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,'axes.edgecolor':'#666666'})
G=['A40','A100','H100','H200','B300','MI300X']; COL=dict(zip(G,['#257de0','#f47230','#00b894','#f2a600','#6a4ce2','#b5179e'])); MK=dict(zip(G,['o','s','^','D','P','v']))
INK='#191919'; GRAY='#666666'
F=pd.read_csv('fits.csv'); O=json.load(open('numbers.json')); NE=json.load(open('numbers_ext.json')); V=json.load(open('voltage_all_numbers.json'))
S4=json.load(open('numbers_synthetic.json')); L40=json.load(open('numbers_l40.json'))
# (a)
fig,a=plt.subplots(figsize=(2.3,1.75))
for g in ['A40','A100','H100','H200']:      # NVIDIA MD workloads only (v63)
    s=F[(F.gpu==g)&(F.code!='FIRESTARTER')]
    a.scatter(s.b1,1e3*s.a2,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,label=f"{g}, $r$={O['gpu'][g]['r']:.2f}")
    xx=np.linspace(0,s.b1.max()*1.05,10); cg=O['gpu'][g]; a.plot(xx,1e3*(cg['a0']+cg['kappa']*xx),color=COL[g],lw=0.8)
a.set_xlabel('floor slope $b_1$ [W/MHz]'); a.set_ylabel('curvature $a_2$ [mW/MHz$^2$]'); a.set_xlim(0,None); a.set_ylim(0,None)
a.legend(frameon=False,loc='upper left',ncol=1,fontsize=5.8,handletextpad=0.1,borderaxespad=0.1,labelspacing=0.15)
fig.savefig(os.path.join(sys.argv[1],'fig_curv.pdf')); fig.savefig('/tmp/fig_curv.png',dpi=220); plt.close(fig)
# (b)
fig,ax=plt.subplots(figsize=(2.15,1.8)); GG=['A40','A100','H100','H200','MI300X']; rng=np.random.default_rng(3)
for i,g in enumerate(GG):
    s=F[(F.gpu==g)&(F.code!='FIRESTARTER')]; fs=F[(F.gpu==g)&(F.code=='FIRESTARTER')]
    ax.scatter(i+0.16*rng.uniform(-1,1,len(s))-0.12,s.ft,s=7,marker=MK[g],color=COL[g],alpha=0.55,lw=0,zorder=2)
    if len(fs): ax.scatter([i-0.12],fs.ft,s=30,marker='*',color=COL[g],edgecolor=INK,linewidth=0.3,zorder=4)
    lo,hi=NE['shared_ci'][f'hinge|{g}']['ft']; ft=NE['hier'][g]['hinge']['ft']
    ax.plot([i+0.18]*2,[lo,hi],color=INK,lw=1.2,zorder=3); ax.plot(i+0.18,ft,'o',ms=3.2,color=INK,zorder=4)
ax.plot(1+0.36,V['A100']['ft_voltage_fit'],'*',ms=7,color='#c0504d',mec='white',mew=0.4,zorder=5)
b300=F[F.gpu=='B300']; ax.scatter([5]*len(b300),b300.ft,s=12,marker=MK['B300'],color=COL['B300'],zorder=3)
ax.scatter([6],[S4['pi']['fit']['ft'] if 'fit' in S4['pi'] else S4['pi']['ft']],s=16,marker='x',color='#555555',zorder=3)
ax.scatter([6.25],[S4['triad']['fit']['ft']],s=14,marker='s',facecolor='white',edgecolor='#555555',linewidth=0.8,zorder=3)
ax.scatter([7],[L40['fit']['ft']],s=16,marker='x',color='#555555',zorder=3)
ax.set_xticks(range(8)); ax.set_xticklabels(GG+['B300','L4','L40'],rotation=40,ha='right')
ax.set_ylabel('transition frequency $f_t$ [MHz]'); ax.set_xlim(-0.6,7.5); ax.grid(axis='x',visible=False); ax.set_ylim(650,2350)
ax.legend(handles=[Line2D([],[],color=GRAY,marker='o',ms=3,lw=0,alpha=0.6,label='MD sweep'),Line2D([],[],color='white',marker='*',mec=INK,ms=6,lw=0,label='FIRESTARTER'),
                   Line2D([],[],color='#555555',marker='x',ms=4,lw=0,label='Pi solver'),Line2D([],[],color='white',marker='s',mec='#555555',ms=3.5,lw=0,label='STREAM Triad'),Line2D([],[],color=INK,marker='o',ms=3,lw=1.2,label='joint fit, 95% CI'),
                   Line2D([],[],color='#c0504d',marker='*',ms=6,lw=0,label='from voltage only')],loc='upper left',fontsize=5.8,handlelength=1.0,borderaxespad=0.0,labelspacing=0.2,frameon=False)
fig.savefig(os.path.join(sys.argv[1],'fig_ft.pdf')); fig.savefig('/tmp/fig_ft.png',dpi=220); plt.close(fig)
print('FIRESTARTER', F[F.code=='FIRESTARTER'][['gpu','ft','b1','a2']].to_string())
