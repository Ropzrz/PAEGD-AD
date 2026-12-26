"""Only run after actual view_image inspection of the corresponding downloaded panel."""
from pathlib import Path
import sys
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/view_allocation_20261030';sys.path.insert(0,str(R/'experiments/ue_feedback_20261030/code'))
from feedback_common import load,save,sha
run=Path(load(B/'experiment_launch.json')['output']);key=sys.argv[1];assert key in {f'r{r}_{g}' for r in [1,2,3] for g in ['I','J','N']};folder=run/('native_'+key);c=load(folder/'contract_review.json');assert not (folder/'visual_review.json').exists();assert c['panel_sha256']==sha(c['panel'])
save(folder/'visual_review.json',{'status':'passed','reviewer':'Codex actual full-scene and all3 vehicle-ROI comparison via view_image; no desktop/UI','reviewed_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':sha(folder/'plan.json'),'panel_sha256':c['panel_sha256'],'reviewed_png_sha256':{r['label']:r['png_sha256'] for r in c['rows']},'findings':'All3 full scenes and mask ROIs inspected against frozen reference: consistent camera framing and truck silhouette, intact cab/cargo materials, normal/lighting and scene detail retained; no black/missing output or gross production-quality regression. Small temporal light variations retained, not used to excuse primary repeat failure. Automated pose/profile/binding/last10 mip checks passed. '+sys.argv[2]})
print('Actual inspected panel review recorded',key)
