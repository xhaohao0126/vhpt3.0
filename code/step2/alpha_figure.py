"""Draw paired differences from the archived tables, without recomputing predictions."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
base=Path('experiments/results/alpha_follow_v1')
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
fig,axes=plt.subplots(1,2,figsize=(11,4.25),sharey=True)
for ax,split,label in zip(axes,['ID','OOD'],['同分布 · 100 例','分布外 · 50 例']):
    v=[]
    for prefix in ('','cgls_'):
        with (base/f'{prefix}{split}.pairs.csv').open() as f:
            v.extend(r for r in csv.DictReader(f) if r['target']=='low_01' and r['reference']=='full_match' and r['metric'] in ('fbp_ssim','tv_ssim','cgls_ssim'))
    assert [r['metric'] for r in v]==['fbp_ssim','tv_ssim','cgls_ssim']
    ax.set_title(label,pad=14,fontsize=14)
    ax.axvline(0,color='#6f7479',ls='--',lw=1.15)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dae0e6',lw=.7)
    for i,r in enumerate(v):
        x,l,h=[float(r[k]) for k in ('diff','lo','hi')]
        c='#197061' if l>0 else '#b55427' if h<0 else '#455c74'
        ax.errorbar(x,2-i,xerr=[[x-l],[h-x]],fmt='o',ms=7,capsize=5,color=c,lw=2)
        ax.text(x,2-i+.21,f'{x:+.5f}',color=c,ha='center',fontsize=11)
    ax.set(xlim=(-.049,.043),ylim=(-.43,2.55),xticks=[-.04,-.02,0,.02,.04],yticks=[2,1,0],yticklabels=['FBP','TV','CGLS'])
    ax.tick_params(axis='y',length=0)
    for side in ['top','left','right']: ax.spines[side].set_visible(False)
fig.subplots_adjust(left=.085,right=.98,top=.78,bottom=.2,wspace=.105)
fig.suptitle('低频调控（α = 0.1）相对固定全频融合的 SSIM 差值',fontsize=16,y=.985)
fig.text(.5,.035,'正值表示低频调控更好。横线为按体模配对重采样的 95% 区间，三个种子先在体模内平均。',ha='center',fontsize=10,color='#445263')
fig.savefig(base/'operators.png',dpi=160)
