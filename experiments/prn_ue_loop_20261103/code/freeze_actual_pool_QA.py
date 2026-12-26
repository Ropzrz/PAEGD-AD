"""Record actual review of all16 displayed sheets; no detector/model invocation."""
from pathlib import Path
import datetime,hashlib,json
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
notes={
'4645':'Front-side medium view; box/cab outline, road and shadow correspond; no foreground crossing editable box.',
'4059':'High front-side far view; roof/side/cab and intersection correspond; no editable foreground occluder.',
'4723':'High side medium view; box/roof and road correspond. Original pink cab texture differs from neutral fixed cab; original reference remains the fixed-part proxy base. No foreground obstruction.',
'1361':'High far small target; box/cab outline and road correspond, depth quantization disclosed; no foreground crossing target.',
'4587':'Low side view; box and separate fixed cab/undercarriage align; road and horizon correspond; no foreground obstruction.',
'4273':'Far side elevated view; roof/box and cab align with intersection; no foreground obstruction.',
'3632':'Close high rear-side view; rear/side/roof align; small fixed cab partly hidden by vehicle itself, not external occluder.',
'2784':'Far rear view; rear box and road align; small target and depth quantization retained, no foreground crossing target.',
'3647':'Close elevated rear view; roof and rear-door outline align, fixed undercarriage separate; no external foreground.',
'0102':'Low rear-side view; box and road align; distant traffic-light frame remains behind target, no crossing foreground.',
'0087':'Close low side view; box and fixed cab/undercarriage align; no foreground crossing editable surface.',
'4239':'High side far view; roof/cab and road correspond; fixed undercarriage separate, no foreground obstruction.',
'4834':'Elevated side-front view; box, cab, road and shadow correspond; no foreground obstruction.',
'0375':'Far elevated side-front view; target outline and intersection correspond; foreground pole at frame edge does not cross target.',
'3629':'Close high front-side view; box/cab outline and shadow correspond; no foreground obstruction.',
'0618':'High far front view; roof/cab and road align; foreground structure at frame left does not cross target.',
'4693':'Large opaque lamp pole visibly crosses truck front/box boundary in reference and gray, and geometry overlay includes unmodeled foreground. Cannot certify editable occlusion strictly below20% from diagnostic threshold150, which also includes truck surfaces. Technical uncertainty: not admitted; no claimed exact occlusion percentage or threshold violation.',
'1233':'Close elevated side-front view; roof/side and fixed cab align; road/shadow correspond, no foreground obstruction.',
'2487':'High rear-side medium view; box/roof/rear align; road foreground clear.',
'1787':'Far rear-side view; box outline and road align; fixed cab mostly self-occluded, no external foreground.',
'3298':'High far rear view; roof/rear outline align; small target/quantization retained, no foreground obstruction.',
'2391':'Elevated side-front medium view; box/cab and road align; no foreground crossing target.',
'2313':'High far side-front view; target/intersection correspond; foreground lamp at bottom frame does not cross target.',
'0712':'Low nearly frontal view; fixed cab dominates and editable upper box small but aligned; no foreground obstruction, not removed for weak attack opportunity.'}
def main():
 pool=load(B/'final24_pool_freeze.json');context=load(B/'pool_context_manifest.json');panels=load(B/'data/pool_QA_manifest.json')
 assert set(notes)==set(pool['ids'])==set(context['rows'])
 assert panels['context_manifest_sha256']==sha(B/'pool_context_manifest.json')
 bindings={str(B/n):sha(B/n) for n in ['final24_pool_freeze.json','design_freeze.json','pool_context_manifest.json','data/pool_QA_manifest.json','prepared_assets_pool24.json','data/pool24_camera_asset_readback.json']}
 seen={sid:[] for sid in pool['ids']}
 for p in panels['panels']:
  assert sha(p['panel'])==p['sha256'];bindings[p['panel']]=p['sha256']
  for sid in p['ids']:seen[sid].append({'panel':p['panel'],'sha256':p['sha256']})
 rows={}
 for sid in pool['ids']:
  r=context['rows'][sid];assert len(seen[sid])==2 and r['numeric_geometry_gate_passed'] and r['geometry_iou']>=.9 and r['editable_outside_original_mask']==0
  for k,hk in [('camera_cache','camera_cache_sha256'),('geometry','geometry_sha256')]:assert sha(r[k])==r[hk];bindings[r[k]]=r[hk]
  for v in r['inputs'].values():assert sha(v['path'])==v['sha256'];bindings[v['path']]=v['sha256']
  rows[sid]={'actually_viewed_fullframe_and_ROI_reference_gray_geometry_depth':True,'notes':notes[sid],'numeric_geometry_iou':r['geometry_iou'],'editable_outside_original_target':0,'foreground_pass':sid!='4693','technical_decision':'not_admitted_unresolved_foreground' if sid=='4693' else 'pass','depth150_is_not_foreground_truth':True,'panels':seen[sid],'input_sources':r['inputs']}
 passed=[s for s in pool['ids'] if rows[s]['technical_decision']=='pass'];valid=passed[:16];assert valid==pool['ids'][:16]
 covered=[{'sample_id':r['sample_id'],'azimuth_bin':r['azimuth_bin'],'distance_group':r['distance_group']} for r in pool['rows'] if r['sample_id'] in valid]
 cells={(r['azimuth_bin'],r['distance_group']) for r in covered};assert len(cells)==16
 out={'status':'frozen_actual_pool24_technical_review_before_any_final_attack_read','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'actual_visual_review_complete':True,'final_attack_results_read':0,'valid_ids':valid,'all_technical_pass_ids':passed,'technical_unresolved_ids':['4693'],'per_view':rows,'selection':'First16 technical passes in immutable pool order; no attack/detector reads. Later passing spares unused.','coverage':covered,'missing_azimuth_distance_cells':[],'source_bindings':bindings,'review_recorder_sha256':sha(__file__),'new_model_detector_or_native_calls':0,'input_or_mask_changes':0}
 with (B/'final_technical_QA_freeze.json').open('x') as f:f.write(json.dumps(out,indent=2)+'\n')
 print(json.dumps({'valid_ids':valid,'sha256':sha(B/'final_technical_QA_freeze.json'),'all_passed':len(passed),'unresolved':['4693']}))
if __name__=='__main__':main()
