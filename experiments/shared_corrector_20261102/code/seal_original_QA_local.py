from pathlib import Path
import datetime,hashlib,json
R=Path(__file__).resolve().parents[3];B=R/'experiments/shared_corrector_20261102';Q=B/'data/original_anchor_QA'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=json.loads((Q/'manifest.json').read_text());assert m['camera_count']==249 and len(m['sheets'])==32
records=[]
for i,row in enumerate(m['sheets']):
 p=Q/('sheet_%02d.png'%i);assert sha(p)==row['sha256']
 records.append({**row,'local_sheet':str(p),'actually_viewed':True})
assert len({r['sample_id'] for sheet in records for r in sheet['source_bindings']})==249
result={'status':'completed_actual_review_all32_sheets_covering249_original_training_cameras','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'actual_visual_review_complete':True,'cameras_viewed':249,'sheets_viewed':32,'sheets':records,
 'source_QA_manifest_sha256':sha(Q/'manifest.json'),'source_anchor_manifest_sha256':m['source_manifest_sha256'],
 'technical_quarantine':{'0708':'Full-resolution source confirms substantial mailbox overlap over lower-left vehicle; geometric editable region does not exclude it (>20% visual gate).','1162':'Severe foreground tree across target, absent from geometric editable mask.'},
 'retained_close_review':{'0097':'Full-resolution review: patterned body texture plus narrow pole/minor foliage; severe >20% occlusion criterion not met. Initial thumbnail suspicion resolved; retained.'},
 'close_views':{sid:{'file':str(R/'MovieRenders'/sid/('LS_TruckRendering.rgb.'+sid+'.png')),'sha256':sha(R/'MovieRenders'/sid/('LS_TruckRendering.rgb.'+sid+'.png'))} for sid in ['0097','0708']},
 'all_views_unoccluded':False,'decision_uses_detector_scores':False,'training_results_read':False,'original_role_counts_unchanged':True,'anchor_fit_count':247,'source_sha256':sha(__file__)}
p=B/'data/original_anchor_actual_QA.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(sha(p))
