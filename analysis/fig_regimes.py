"""Fig. 6b: measured energy-optimal clock relative to f_t for every workload class. MD and FIRESTARTER: per-sweep f* / f_t;
LLM decode: optimum on the five-clock grid of 155 configurations over the H200 joint f_t; L4/L40: Pi and Triad sweeps.
Usage: python fig_regimes.py <figdir>"""
import sys, os, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','TeX Gyre Termes'],'mathtext.fontset':'stix','font.size':7.5,'axes.labelsize':7.5,
 'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
 'grid.color':'#e6e6e6','grid.linewidth':0.4,'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,'axes.edgecolor':'#666666'})
R=pd.read_csv('results.csv'); NE=json.load(open('numbers_ext.json')); LL=json.load(open('llm_numbers.json'))
S4=json.load(open('numbers_synthetic.json')); L40=json.load(open('numbers_l40.json'))
CB,BD,MB='#257de0','#b5179e','#f47230'
rows=[]
md=R[R.code!='FIRESTARTER']
rows.append(('MD A40–H200', (md[md.gpu.isin(['A40','A100','H100','H200'])].fstar/md[md.gpu.isin(['A40','A100','H100','H200'])].ft).values, CB, None))
rows.append(('MD B300', (md[md.gpu=='B300'].fstar/md[md.gpu=='B300'].ft).values, CB, None))
fs=R[R.code=='FIRESTARTER']; rows.append(('FIRESTARTER', (fs.fstar/fs.ft).values, CB, None))
rows.append(('Pi L4', np.array([S4['pi']['f_opt']/S4['pi']['fit']['ft']]), CB, None))
rows.append(('Pi L40', np.array([L40['f_opt']/L40['fit']['ft']]), CB, None))
rows.append(('MD MI300X', (md[md.gpu=='MI300X'].fstar/md[md.gpu=='MI300X'].ft).values, BD, None))
ftH=NE['hier']['H200']['hinge']['ft']; cnt=LL['opt_counts']
rows.append(('decode H200', np.array([int(k)/ftH for k in cnt]), MB, np.array([cnt[k] for k in cnt])))
rows.append(('Triad L4', np.array([S4['triad']['f_opt_smoothed']/S4['pi']['fit']['ft']]), MB, None))
fig,a=plt.subplots(figsize=(1.45,1.85)); rng=np.random.default_rng(1); n=len(rows)
for i,(lab,v,c,w) in enumerate(rows):
    y=n-1-i
    if w is None: a.scatter(v,y+0.12*rng.uniform(-1,1,len(v)),s=8,color=c,alpha=0.75,lw=0,zorder=3)
    else:
        a.scatter(v,[y]*len(v),s=4+0.8*w,color=c,alpha=0.75,lw=0,zorder=3)
        for x,k in zip(v,w): a.text(x,y+0.33,str(k),ha='center',fontsize=5.5,color=c)
FSM=json.load(open('numbers_fs_mi300x.json'))   # v68: MI300X FIRESTARTER, power-limit bound; over the MI300X MD median f_t
yfs=n-1-[r[0] for r in rows].index('FIRESTARTER'); a.scatter([FSM['fstar_over_ft_md']],[yfs],s=30,marker='*',color=BD,edgecolor='#191919',linewidth=0.3,zorder=4)
print('MI300X FIRESTARTER', round(FSM['fstar_over_ft_md'],2))
a.axvline(1,color='#191919',lw=0.8,ls=':'); a.set_yticks(range(n)); a.set_yticklabels([r[0] for r in rows][::-1])
a.set_xscale('log'); a.set_xticks([0.25,0.5,1,2]); a.set_xticklabels(['.25','.5','1','2']); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xlim(0.2,2.3); a.set_ylim(-0.75,n-0.3)
a.set_xlabel(r'measured optimum / $f_t$'); a.grid(axis='y',visible=False)
a.text(0.215,n-1,'compute-bound',fontsize=6,color=CB,va='center'); a.text(0.215,n-2,'memory- or\nhost-bound',fontsize=6,color=MB,va='center'); a.text(0.215,n-3.1,'at boundary',fontsize=6,color=BD,va='center')
fig.savefig(os.path.join(sys.argv[1],'fig_regimes.pdf')); fig.savefig('/tmp/fig_regimes.png',dpi=300); plt.close(fig)
for lab,v,c,w in rows: print(lab, np.round(np.min(v),2), np.round(np.max(v),2))
