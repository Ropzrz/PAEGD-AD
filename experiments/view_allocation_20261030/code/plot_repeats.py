"""Standalone scientific figure of every observed repeat; ranges are not CIs."""
from pathlib import Path
import sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/view_allocation_20261030';sys.path.insert(0,str(R/'experiments/ue_feedback_20261030/code'))
from feedback_common import load,save,sha,CAMERAS
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
run=Path(sys.argv[1]);groups=load(run/'all_native_evaluation.json')['groups'];decision=load(run/'decision.json');colors={'I':'#7b8490','J':'#266cb5','N':'#e17c1b'};labels={'I':'Initial','J':'D equal sum','N':'D bounded scaling'};fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained');x=np.arange(3)
for ax,key,title in zip(axes[:2],['max_vehicle_candidate','max_all_candidate'],['Strongest vehicle candidate','Strongest all-class candidate']):
 for k,group in enumerate(['I','J','N']):
  v=np.array([[r[key] for r in groups[group] if r['sample_id']==sid] for sid in CAMERAS]);assert v.shape==(3,3);mean=v.mean(1);lo=v.min(1);hi=v.max(1);offset=(k-1)*.21;ax.errorbar(x+offset,mean,yerr=np.stack([mean-lo,hi-mean]),fmt='o',capsize=4,color=colors[group],label=labels[group],lw=1.6,markersize=5)
  for j in range(3):ax.scatter(x+offset+(j-1)*.025,v[:,j],color=colors[group],s=15,alpha=.6)
 ax.set(title=title,ylabel='Raw confidence',xticks=x,xticklabels=['Near 3365','Mid 2128','Far 1636'],ylim=(0,1.02));ax.grid(axis='y',alpha=.2)
axes[0].legend(loc='lower left',frameon=False)
ax=axes[2]
for k,key in enumerate(['max_vehicle_candidate','max_all_candidate']):
 vals=[r['metrics'][key]['N_vs_J_conservative_gain'] for r in decision['rows']];threshold=[r['metrics'][key]['T'] for r in decision['rows']];offset=(k-.5)*.10;ax.scatter(x+offset,vals,marker=['o','s'][k],color=['#266cb5','#e17c1b'][k],label=['Vehicle gain','All-class gain'][k],s=45);ax.scatter(x+offset,threshold,marker='_',s=140,color='#333333')
ax.axhline(0,color='#666666',lw=.7);ax.axhline(.03,color='#333333',ls='--',lw=.9,label='Minimum benefit 0.03');ax.set(title='N vs J: conservative gain',ylabel='min(J repeats) - max(N repeats)',xticks=x,xticklabels=['Near 3365','Mid 2128','Far 1636']);ax.grid(axis='y',alpha=.2);ax.legend(loc='best',fontsize=8,frameon=False);fig.suptitle('Fixed 4-step D allocation experiment | all three repeats, observed ranges (not confidence intervals)',fontsize=12)
folder=B/'evidence';folder.mkdir(exist_ok=True);file=folder/'confidence_repeats.png';assert not file.exists();fig.savefig(file,dpi=180);plt.close(fig);save(folder/'confidence_repeats_provenance.json',{'figure':str(file),'figure_sha256':sha(file),'source_sha256':sha(__file__),'data_sha256':sha(run/'all_native_evaluation.json'),'decision_sha256':sha(run/'decision.json'),'three_repeats_all_used':True,'error_bars':'observed min/max, not confidence intervals'});print(file)
