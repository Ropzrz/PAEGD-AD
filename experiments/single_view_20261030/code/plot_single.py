"""All18 observed confidences; two distinct S textures; ranges, not confidence intervals."""
import sys
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/single_view_20261030';sys.path.insert(0,str(R/'experiments/ue_feedback_20261030/code'))
from feedback_common import load,save,sha
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
run=Path(sys.argv[1]);data=load(run/'all_native_evaluation.json')['targets'];d=load(run/'decision.json');PAIR=['2128','1636'];colors={'I':'#7e8792','J':'#266db6','S':'#df7c20'};x=np.arange(2);fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
for ax,metric,title in zip(axes[:2],['max_vehicle_candidate','max_all_candidate'],['Strongest vehicle candidate','Strongest all-class candidate']):
 for k,g in enumerate(['I','J','S']):
  v=np.array([[r[metric] for r in data[sid][g]] for sid in PAIR]);assert v.shape==(2,3);mu=v.mean(1);lo=v.min(1);hi=v.max(1);offset=(k-1)*.22;ax.errorbar(x+offset,mu,yerr=np.stack([mu-lo,hi-mu]),fmt='o',capsize=4,color=colors[g],label={'I':'Initial I','J':'Frozen joint J','S':'Own single-view (two PNGs)'}[g],markersize=5)
  for r in range(3):ax.scatter(x+offset+(r-1)*.025,v[:,r],color=colors[g],alpha=.65,s=16)
 ax.set(title=title,ylabel='Raw confidence',xticks=x,xticklabels=['2128 / S2128','1636 / S1636'],ylim=(0,1.02));ax.grid(axis='y',alpha=.2)
axes[0].legend(loc='lower left',fontsize=8,frameon=False)
ax=axes[2]
for k,ref in enumerate(['I','J']):
 for j,metric in enumerate(['max_vehicle_candidate','max_all_candidate']):
  offset=(k-.5)*.2+(j-.5)*.06;values=[d['targets'][sid]['metrics'][metric]['gains'][ref]['lower'] for sid in PAIR];ax.scatter(x+offset,values,marker=['o','s'][j],color=['#266db6','#df7c20'][k],s=40,label=['V','S'][j]+' vs '+ref)
ax.axhline(0,color='#777777',lw=.7);ax.axhline(.03,color='#333333',ls='--',lw=.9,label='Minimum benefit0.03');ax.set(title='Single-view conservative benefit',ylabel='min(reference repeats) - max(own S repeats)',xticks=x,xticklabels=['2128 / S2128','1636 / S1636']);ax.grid(axis='y',alpha=.2);ax.legend(loc='best',fontsize=8,frameon=False);fig.suptitle('Corresponding views only, two different single-view PNGs | 3 repeats, observed ranges (not CIs)',fontsize=12)
folder=B/'evidence';folder.mkdir(exist_ok=True);file=folder/'single_pair_repeats.png';assert not file.exists();fig.savefig(file,dpi=180);plt.close(fig);save(folder/'single_pair_repeats_provenance.json',{'figure':str(file),'figure_sha256':sha(file),'source_sha256':sha(__file__),'data_sha256':sha(run/'all_native_evaluation.json'),'decision_sha256':sha(run/'decision.json'),'all18_repeats_used':True,'two_distinct_S_PNGs_not_shared_texture':True,'error_bars':'observed min/max, not confidence intervals'});print(file)
