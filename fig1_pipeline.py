"""Illustrative pipeline schematic with the actual EEG resampling branches (no data needed)."""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
out=Path(os.environ.get('SEED7_OUT',Path(__file__).resolve().parent/'outputs'))/'figures'
out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(9,5.4)); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis('off')
colors={'eeg':('#E9F1F8','#31648C'),'eye':('#EAF5EF','#467D62'),'shared':('#F2F3F5','#596570'),'model':('#FEF2E3','#B07A39'),'out':('#EDEAF8','#6E5D98')}
def box(x,y,w,h,title,sub,kind):
    fc,ec=colors[kind]; ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.35,rounding_size=1.1',fc=fc,ec=ec,lw=1.05))
    ax.text(x+w/2,y+h-1.6,title,ha='center',va='top',fontsize=8,fontweight='bold',color='#1E2934')
    if sub: ax.text(x+w/2,y+h-4.4,sub,ha='center',va='top',fontsize=7,linespacing=1.25,color='#354655')
def arrow(a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=.9,color='#46535D',shrinkA=0,shrinkB=0,mutation_scale=9))
box(2,47,15,10,'Raw EEG','1000 Hz\n62 channels','eeg'); box(22,47,16,10,'Resample','1000 → 500 Hz','eeg'); arrow((17.5,52),(21.5,52))
box(43,47,23,10,'ICA fitting branch','250 Hz; 1–100 Hz\nICA + ICLabel','eeg'); arrow((38.5,52),(42.5,52))
box(43,31,23,11,'Analysis branch','200 Hz; 0.1–70 Hz\n50 Hz notch; CAR','eeg'); ax.plot([40.5,40.5],[52,36.5],color='#46535D',lw=.9); arrow((40.5,36.5),(42.5,36.5))
arrow((54.5,46.5),(54.5,42.5)); ax.text(56,44.5,'ICA applied',ha='left',va='center',fontsize=7,color='#354655')
box(72,31,25,11,'EEG features','10 measures × 62 channels\n620 features per 4 s','eeg'); arrow((66.5,36.5),(71.5,36.5))
box(2,16,18,10,'Raw eye data','Tobii eye tracking','eye'); box(25,16,34,10,'Eye features','20 raw + 12 supplied features\n32 features per 4 s','eye'); arrow((20.5,21),(24.5,21))
box(72,16,25,10,'Normalise and smooth','Participant/session (EEG);\nparticipant (eye); LDS','shared'); arrow((84.5,30.5),(84.5,26.5)); arrow((59.5,21),(71.5,21))
for x,title,desc in [(2,'EEG-only TabM','620'),(27,'Eye-only TabM','32'),(52,'Early fusion TabM','652')]:
    box(x,2,21,9,title,desc+' features','model')
    ax.plot([x+10.5,x+10.5],[11.4,13.5],color='#46535D',lw=.9)
ax.plot([12.5,84.5],[13.5,13.5],color='#46535D',lw=.9); arrow((84.5,15.5),(84.5,13.5))
for x in (12.5,37.5,62.5): arrow((x,13.5),(x,11.4))
box(79,2,18,9,'Late fusion','Product rule\n7 emotions','out')
# Output links run along lower margin to avoid crossing model boxes.
for x in (12.5,37.5,62.5): ax.plot([x,x],[1.6,.7],color='#46535D',lw=.8)
ax.plot([12.5,88],[.7,.7],color='#46535D',lw=.8); arrow((88,.7),(88,1.6))
fig.savefig(out/'fig1_pipeline.png',dpi=600,bbox_inches='tight',facecolor='white'); fig.savefig(out/'fig1_pipeline.pdf',bbox_inches='tight'); plt.close(fig)
