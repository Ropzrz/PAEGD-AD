"""Record already-viewed panels only, not an automated image judgment."""
from pathlib import Path
import datetime,hashlib,json
R=Path(__file__).resolve().parents[3];B=R/'experiments/shared_corrector_20261102'
ids=['0041','0088','0089','0231','0381','0434','0512','0608','0649']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
root=B/'data/cache_QA';manifest=json.loads((root/'manifest.json').read_text())
rows=[]
for sid in ids:
 p=root/'qa'/(sid+'.png');assert sid in manifest['cameras'] and p.is_file()
 rows.append({'sample_id':sid,'local_panel':str(p),'panel_sha256':sha(p),'server_panel':manifest['cameras'][sid]['QA_panel'],'actual_viewed':True,
 'finding':'Framing, target geometry and editable mask correspond; no empty render or newly introduced target occluder observed. Proxy appearance differences retained, not efficacy approval.'})
receipt={'status':'actual_visual_review_prefix9_only','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'actual_reviewed_count':9,'total_panels':41,
 'all_actual_visual_review_complete':False,'cache_manifest_sha256':sha(root/'manifest.json'),'panels':rows,
 'specific_context':'0512 has existing foreground tree/roof context; 0649 is a high top view with a small target. Neither is removed for detection performance.',
 'source_sha256':sha(__file__)}
p=B/'data/actual_QA_prefix9.json';assert not p.exists();p.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({'reviewed':9,'remaining':32,'receipt_sha256':sha(p)}))
