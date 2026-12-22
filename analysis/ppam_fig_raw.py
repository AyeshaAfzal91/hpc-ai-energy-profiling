import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__)))
from subcap import bottom_subcaptions, save_panels
import sys; sys.path.insert(0,'/home/claude/analysis_u')
import numpy as np, pandas as pd, json
exec(open('/home/claude/analysis_u/figs.py').read().split('OUT=')[0])  # styles
from ppam_data_raw import *
R=pd.read_csv('/home/claude/analysis_u/results.csv'); O=json.load(open('/home/claude/analysis_u/numbers.json'))
md=R[(R.code!='FIRESTARTER')&(R.gpu=='H200')]
ft=O['gpu']['H200']['ft_med']; feq5=O['gpu']['H200']['feq5_med']
# model colors are not the GPU colors; GQA-ctrl is a gray control
ACOL=dict(zip(ARCH,['#6a4ce2','#56B4E9','#CC79A7','#8a8a8a','#D55E00'])); AMK=dict(zip(ARCH,['o','s','^','v','D']))
fig,ax=plt.subplots(1,2,figsize=(3.5,1.85),gridspec_kw=dict(wspace=0.5,width_ratios=[1,1.15]))
a=ax[0]
def strip(x0,vals,col,mk,lab=None,step=None):
    vals=np.asarray(vals)
    for v in np.unique(vals):
        n=(vals==v).sum(); a.scatter([x0],[v],s=10+5*n,color=col,marker=mk,edgecolor='white',linewidth=0.4,zorder=3)
        a.text(x0+0.22,v,str(n),fontsize=7,va='center',color=INK)
v_=np.sort(md.fstar.values); 
for v in np.unique(v_):
    n=(v_==v).sum(); xs=(np.arange(n)-(n-1)/2)*0.13
    a.scatter(xs,[v]*n,s=9,color='#666666',edgecolor='white',linewidth=0.3,zorder=3)
for j,L in enumerate([4096,16384]):
    vals=[v for A in ARCH for v in OPT[L][A]]
    strip(1+j*1.0,vals,INK if j==1 else '#8a8a8a','s')
a.axhline(ft,color=INK,lw=0.7,ls=':'); a.text(2.45,ft-55,'$f_t$',fontsize=7,va='center',ha='right')
a.axhline(feq5,color=INK,lw=0.7,ls='--'); a.text(2.45,feq5+60,'Eq. (6)',fontsize=7,va='center',ha='right')
a.set_xticks([0,1,2]); a.set_xticklabels(['MD','decode\n4K','decode\n16K'],fontsize=7)
a.set_xlim(-0.7,2.5); a.set_ylim(250,1700); a.set_ylabel('energy-optimal clock [MHz]'); a.set_title('(a) H200: two regimes',fontsize=7.5)
a=ax[1]
for A in ARCH:
    a.plot(BS,SAVE_VS_CAP[16384][A],color=ACOL[A],marker=AMK[A],ms=3.2,lw=1.0,label=A)
    a.plot(BS,SAVE_VS_CAP[4096][A],color=ACOL[A],lw=0.6,ls=':',alpha=0.9)
a.axhline(0,color=GRAY,lw=0.6)
a.set_xscale('log',base=2); a.set_xticks(BS); a.set_xticklabels([str(b) for b in BS]); a.set_xlabel('batch size'); a.set_ylabel('clock saving over best cap [%]')
a.set_ylim(-5,50); a.set_title('(b) LLM decode, 16K (dotted: 4K)',fontsize=7.5)
a.legend(frameon=False,fontsize=6,loc='upper center',ncol=3,handlelength=1.4,columnspacing=0.5,borderaxespad=0.15,labelspacing=0.2)
save_panels(fig, '/home/claude/analysis_u/figs_out/fig7'); plt.close(fig)
vals=[v for L in OPT for A in ARCH for v in OPT[L][A]]
print('n',len(vals),'<=780',sum(v<=780 for v in vals),'1185',sum(v==1185 for v in vals),'>1185',sum(v>1185 for v in vals),'ft',ft,'eq5',feq5,'MD',md.fstar.min(),md.fstar.max())
