"""Fig. 6a (v68): best capped over best clocked energy against the power at the clock optimum over the lowest cap applied.
MD workloads (caps.csv, 72), FIRESTARTER on A40-H200 (caps.csv) and MI300X (numbers_fs_mi300x.json), LLM decode on the H200
(llm_caps_vs_clock.csv: 120 workloads with all five clocks and caps), and the L4 Pi solver and STREAM Triad
(numbers_synthetic.json; lowest cap 40 W). Group means are over the MD workloads, as in the text.
Usage: python fig6a_v68.py <figdir>"""
import sys, os, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','TeX Gyre Termes'],'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6,'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.4,
 'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,'axes.edgecolor':'#666666','text.color':'#191919','axes.labelcolor':'#191919'})
G=['A40','A100','H100','H200','B300','MI300X']; COL=dict(zip(G,['#257de0','#f47230','#00b894','#f2a600','#6a4ce2','#b5179e'])); MK=dict(zip(G,['o','s','^','D','P','v']))
GRAY='#666666'; INK='#191919'
C=pd.read_csv('caps.csv'); FSM=json.load(open('numbers_fs_mi300x.json')); LL=pd.read_csv('llm_caps_vs_clock.csv'); LL=LL[LL.nclk==5]
S4=json.load(open('numbers_synthetic.json'))
fig,a=plt.subplots(figsize=(2.3,1.85))
# LLM decode (H200), behind everything
a.scatter(LL.x,LL.ratio,s=7,marker='o',facecolor='none',edgecolor='#9a9a9a',linewidth=0.5,zorder=1)
for g in G:
    s=C[C.gpu==g]; md=s[s.code!='FIRESTARTER']; fs=s[s.code=='FIRESTARTER']
    a.scatter(md.Wstar/md.capmin,md.ratio,s=11,marker=MK[g],color=COL[g],edgecolor='white',linewidth=0.4,zorder=3)
    a.scatter(fs.Wstar/fs.capmin,fs.ratio,s=50,marker='*',color=COL[g],edgecolor=INK,linewidth=0.4,zorder=4)
a.scatter([FSM['Wstar']/FSM['capmin']],[FSM['cap_ratio']],s=50,marker='*',color=COL['MI300X'],edgecolor=INK,linewidth=0.4,zorder=4)
# L4 microbenchmarks (lowest cap 40 W)
a.scatter([S4['pi']['W_at_opt']/40],[1+S4['cap_pi']['penalty']],s=22,marker='X',color=INK,edgecolor='white',linewidth=0.4,zorder=4)
a.scatter([S4['triad']['W_at_opt']/40],[1+S4['cap_stream']['penalty']],s=22,marker='X',facecolor='white',edgecolor=INK,linewidth=0.6,zorder=4)
md=C[C.code!='FIRESTARTER']; u=md[md.Wstar<md.capmin]; r=md[md.Wstar>=md.capmin]
a.axvline(1,color=GRAY,lw=0.7,ls='--',zorder=2)
ytop=1.74
a.text(0.95,ytop,f'unreachable\n{len(u)} MD wkl.\nmean +{100*(u.ratio.mean()-1):.1f}%',fontsize=6,color=GRAY,ha='right',va='top',linespacing=1.15)
a.text(1.05,ytop,f'reachable\n{len(r)} MD wkl.\nmean +{100*(r.ratio.mean()-1):.1f}%',fontsize=6,color=GRAY,ha='left',va='top',linespacing=1.15)
a.set_xlabel('$W(f^*_E)$ / lowest cap applied'); a.set_ylabel(r'$E^*_{\rm cap}/E^*_{\rm clock}$')
a.set_ylim(0.96,1.76); a.set_yticks([1.0,1.1,1.2,1.3,1.4,1.5]); a.set_xlim(0.3,2.6); a.set_xticks([0.5,1,1.5,2,2.5])
h1=[Line2D([],[],ls='',marker=MK[g],color=COL[g],ms=3.6,label=g) for g in G]
h2=[Line2D([],[],ls='',marker='*',color='0.75',mec=INK,mew=0.4,ms=6.5,label='FIRESTARTER'),
    Line2D([],[],ls='',marker='o',mfc='none',mec='#9a9a9a',mew=0.5,ms=3,label='decode (H200)'),
    Line2D([],[],ls='',marker='X',color=INK,ms=4,label='Pi (L4)'),
    Line2D([],[],ls='',marker='X',mfc='white',mec=INK,mew=0.6,ms=4,label='Triad (L4)')]
l1=a.legend(handles=h1,frameon=False,loc='upper right',bbox_to_anchor=(1.0,0.73),handletextpad=0.1,borderaxespad=0,labelspacing=0.15,ncol=2,columnspacing=0.6)
a.add_artist(l1)
a.legend(handles=h2,frameon=False,loc='upper right',bbox_to_anchor=(1.0,0.50),handletextpad=0.2,borderaxespad=0,labelspacing=0.15)
fig.savefig(os.path.join(sys.argv[1],'fig6_a.pdf')); fig.savefig('/tmp/fig6_a.png',dpi=300)
print('MD unreach',len(u),u.ratio.mean(),u.ratio.max(),'reach',len(r),r.ratio.mean(),r.ratio.max())
print('decode n',len(LL),'unreach',(LL.x<1).sum(),LL[LL.x<1].ratio.mean(),'reach',(LL.x>=1).sum(),LL[LL.x>=1].ratio.mean(),LL[LL.x>=1].ratio.min(),LL[LL.x>=1].ratio.max(),
      'decode W* range',LL.Wstar.min(),LL.Wstar.max())
print('FS ratios',sorted(C[C.code=='FIRESTARTER'].ratio.round(3).tolist()+[round(FSM['cap_ratio'],3)]))
