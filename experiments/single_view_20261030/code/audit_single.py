"""Independent complete18-image audit; no new model gradients or image acquisition."""
import sys,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';ALLOC=R/'experiments/view_allocation_20261030';PRE=R/'experiments/survival_anchor_20261030';B=R/'experiments/single_view_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import sha,load,save,rgb,metrics,projected_step,bounded_quantize,check_bounds,PRN,PRN_SHA
from target_gates import evaluate,PAIR
RUN=Path(sys.argv[1]);checks=[]
def require(name,condition,evidence):
 checks.append({'requirement':name,'passed':bool(condition),'evidence':str(evidence)});assert condition,name
def bindings(items):
 for p,h in items.items():assert sha(p)==h,p
def visual(folder):
 p=load(folder/'plan.json');s=load(folder/'status.json');e=load(folder/'official_evaluation.json');c=load(folder/'contract_review.json');v=load(folder/'visual_review.json')
 assert s['status']=='completed_awaiting_quality_and_memory_review' and len(p['jobs'])==len(s['results'])==len(c['rows'])==len(e['rows'])==2
 assert sha(folder/'plan.json')==s['plan_sha256']==c['plan_sha256']==v['plan_sha256']==e['plan_sha256'];assert v['status']=='passed' and v['panel_sha256']==c['panel_sha256']==sha(c['panel']) and v['reviewed_png_sha256']=={r['label']:r['png_sha256'] for r in c['rows']}
 assert p['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
 for r in e['rows']:
  assert r['sample_id'] in PAIR and sha(r['png'])==r['png_sha256'];j=next(j for j in p['jobs'] if j['label']==r['label']);assert sha(j['texture_replay']['png'])==j['texture_replay']['png_sha256']==r['texture_sha256']
 return e
def main():
 state=load(RUN/'status.json');freeze=load(B/'experiment_freeze.json');pre=load(B/'feasibility_precheck.json');gen=load(RUN/'generate/status.json');predict=load(RUN/'predict/status.json');pngs=load(RUN/'all_png_freeze.json')['pngs'];cfg=load(PRE/'frozen/config.json');candidate=load(RUN/'candidate_check.json');proxy=load(RUN/'proxy_evaluation.json')['targets']
 require('Actual full18 corresponding-view experiment reached completed branch',state['status']=='completed18_target_pair_evaluation_pending_audit',RUN/'status.json');bindings(freeze['source_bindings']);bindings(pre['source_bindings']);bindings(gen['source_bindings']);bindings(predict['source_bindings'])
 require('8 meaningful frozen contract/routing tests passed before candidate generation and UE',load(B/'test_contracts.py.result.json')['returncode']==0 and 'Ran 8 tests' in load(B/'test_contracts.py.result.json')['stderr'],B/'test_contracts.py.result.json')
 require('Cached finite two-target gradient/active-boundary/projection/quantization feasibility, zero newUE/PRN/backward',pre['status']=='passed_cached_pair_feasibility_no_newUE' and pre['new_UE_images']==pre['fresh_gradients']==pre['prn_updates']==0 and {r['sample_id'] for r in pre['rows']}==set(PAIR) and all(r['gradient_RMS']>=1e-6 and r['quantized_increment']['max_255']>0 for r in pre['rows']),B/'feasibility_precheck.json')
 base=rgb(pre['I']['png']).astype(float);origin=rgb(pre['global_reference_png']).astype(float);assert sha(pre['I']['png'])==pre['I']['sha256']==cfg['initial_sha256'];assert sha(pre['global_reference_png'])==pre['global_reference_sha256']==freeze['global_reference_sha256'];dose={};step_rows=[]
 for sid in PAIR:
  x=gen['targets'][sid];assert x['target']==sid and len(x['steps'])==x['view_gradient_evaluations']==x['gradient_steps']==4 and x['initial_sha256']==pre['I']['sha256'] and x['initial_float_identity'];assert sha(x['reference']['file'])==x['reference']['sha256'];t=base.copy()
  for i,step in enumerate(x['steps'],1):
   assert step['step']==i and step['target']==sid and sha(step['gradient_file'])==step['gradient_sha256'];g=np.load(step['gradient_file']);assert np.isfinite(g).all() and g.shape==(512,512,3)
   # Restore original Torch CHW -> HWC numpy strides before the original float64 reduction.
   original_layout=g.transpose(2,0,1).copy().transpose(1,2,0);previous=t.copy();t,p=projected_step(t,original_layout,base,origin);assert p['step']['rms_255']<=.250001 and p['step']['max_255']<=1.000001;assert all(abs(p['relative_initial'][k]-step['relative_initial'][k])<1e-7 for k in ['rms_255','max_255']);step_rows.append({'target':sid,'step':i,'actual_increment':metrics(t,previous),'relative_block':metrics(t,base),'relative_global':metrics(t,origin),'preupdate':step['preupdate']})
  assert sha(x['continuous_texture'])==x['continuous_texture_sha256'] and np.allclose(t,np.load(x['continuous_texture']),rtol=0,atol=1e-10);q,quant=bounded_quantize(t,base,origin);assert np.array_equal(q,rgb(x['texture_png'])) and check_bounds(q,base,origin) and np.any(q.astype(float)!=base) and sha(x['texture_png'])==x['texture_sha256']==pngs['S'][sid]['sha256'];dose[sid]={'block':metrics(q,base),'global':metrics(q,origin),'quantization':quant}
 require('Exactly4 own-target gradients each,8 new total; unchanged original update/quantization and bf global reference',gen['status']=='completed_generate' and gen['fresh_target_gradients']==state['new_target_gradients']==8 and set(gen['targets'])==set(PAIR),RUN/'generate/status.json')
 arun=Path(load(ALLOC/'experiment_launch.json')['output']);oldj=load(arun/'generate/status.json')['groups']['J'];require('Joint control is exact previous frozen J with12 historical view gradients, not equal compute or newly chosen texture',sha(pre['J']['png'])==pre['J']['sha256']==oldj['texture_sha256']=='2d7b47448e99ddbf1ab4962ac7d0d79db7dd81977e8a8dd0bb1367833e92510f' and oldj['gradient_view_evaluations']==pre['J_original_view_gradients']==freeze['J_historical_joint_gradient_count']==12 and not freeze['equal_total_gradient_compute_claim_allowed'],B/'feasibility_precheck.json')
 ledger=load(RUN/'codec_entries.json');newrequests=0
 for file in set([ledger['I'],ledger['J'],*ledger['S'].values()]):
  e=load(file);assert sha(e['response'])==e['response_sha256'] and len(e['mips'])==10 and e['encoder']=='UE5 Oodle Texture' and e['oodle_rdo']==0 and e['oodle_effort']==20
  for mip in e['mips']:assert sha(mip['file'])==mip['sha256']
  if Path(file).is_relative_to(RUN):newrequests+=e['actual_new_requests']
 for sid in PAIR:
  assert load(ledger['S'][sid])['png_sha256']==pngs['S'][sid]['sha256'];assert load(ledger['S'][sid])['mips'][2]['sha256']!=load(ledger['I'])['mips'][2]['sha256']
  assert candidate['targets'][sid]['corresponding_RGB8_proxy_changed'];assert predict['targets'][sid]['states']['S']['scene_change_vs_I']['max_255']>0
  for group in ['I','J','S']:
   row=proxy[sid][group];assert row['sample_id']==sid and row['texture_sha256']==pngs[group][sid]['sha256'] and sha(row['png'])==row['png_sha256'];assert np.isfinite([row['loss'],row['max_vehicle_candidate'],row['max_all_candidate']]).all()
 require('Both real-coded finalPNGs nonzero/finite, sameRGB8 proxy, no MRQ until encoded-candidate checks passed',candidate['status']=='passed_two_encoded_candidates_before_any_newMRQ' and candidate['new_UE_images']==0 and newrequests==state['new_codec_requests']==ledger['actual_new_requests']<=2,RUN/'candidate_check.json')
 allgroups={sid:{g:[] for g in ['I','J','S']} for sid in PAIR};frames=[];order=[]
 schedule=[(1,['I','J','S'],['2128','1636']),(2,['J','S','I'],['1636','2128']),(3,['S','I','J'],['2128','1636'])]
 for rep,conditions,views in schedule:
  for group in conditions:
   key=f'r{rep}_{group}';folder=Path(state['native_folders'][key]);r=visual(folder);assert (RUN/'all_png_freeze.json').stat().st_mtime_ns<(folder/'plan.json').stat().st_mtime_ns and (RUN/'candidate_check.json').stat().st_mtime_ns<(folder/'plan.json').stat().st_mtime_ns
   assert [x['sample_id'] for x in r['rows']]==views
   for row in r['rows']:
    sid=row['sample_id'];assert row['texture_sha256']==pngs[group][sid]['sha256'];frames.append(row);order.append([rep,group,sid]);allgroups[sid][group].append({**row,'repeat':rep,'method':group,'candidate_label':'S'+sid if group=='S' else group})
 require('Exact balanced/rotated18 image order,3 repetitions/state/target, corresponding S only, no early stop or extra repeats',len(state['native_folders'])==9 and len(frames)==len(list(RUN.glob('native_*/images/**/*.png')))==state['new_UE_images']==18 and order==freeze['sampling_order'] and allgroups==load(RUN/'all_native_evaluation.json')['targets'],RUN/'all_native_evaluation.json')
 decision=evaluate(allgroups,proxy);require('Independent per-target primary ranges/conservative I/J gains/formal detections and explicit uncertainty/routes recomputed',decision==load(RUN/'decision.json') and not decision['shared_texture_success_claim_allowed'] and not decision['near_preservation_claim_allowed'],RUN/'decision.json')
 previous=Path(load(PRE/'experiment_launch.json')['output']);oldgen=load(previous/'generate/status.json');oldbase=load(Path(load(PRE/'baseline_launch.json')['output'])/'status.json')
 for sid in PAIR:
  m=oldgen['editable_masks'][sid];assert sha(m['file'])==m['sha256'];outside=~np.load(m['file'])[0,0].astype(bool);native=oldbase['results'][sid+'_initial'];assert sha(native['png'])==native['sha256']
  with Image.open(native['png']) as im:u=np.array(im.convert('RGB'))
  for group in ['I','J','S']:
   with Image.open(proxy[sid][group]['png']) as im:pixels=np.array(im.convert('RGB'))
   assert np.array_equal(pixels[outside],u[outside])
 require('Original editable region outside pixels exact, frozen PRN state, no new near/final6 reads or training',sha(PRN)==PRN_SHA and gen['checkpoint_state_unchanged'] and predict['checkpoint_state_unchanged'] and gen['prn_updates']==predict['prn_updates']==state['prn_updates']==state['near_UE_images']==state['final6_images_read']==0,RUN/'generate/status.json')
 for w in [gen,predict]:
  for file in w['source_bindings']:
   if str(R/'MovieRenders')+'/' in file:assert Path(file).relative_to(R/'MovieRenders').parts[0] in PAIR
 oldrun=OLD/'run_20261030_080549_UTC';preserved=load(oldrun/'original_baseline_preservation.json');resources=load(oldrun/'protected_resource_inventory_audit.json');inventory=R/'archive/cleanup_20261030/original_inventory.json';assert sha(inventory)==resources['original_inventory_sha256'];count=0
 for name,row in preserved['files'].items():assert sha(R/name)==row['sha256']
 for row in load(inventory):
  if row['old'].split('/')[0] not in {'MovieRenders','images','Truck','material_alignment','ue_transfer','prn_region_adapt','prn_weights_paperloss100_tmux'}:continue
  st=(R/row['old']).stat();assert (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(row['device'],row['inode'],row['bytes'],row['mtime_ns']);count+=1
 require('Original249/61/3,313gray,models/oldtextures/failures retained, no retrospective acceptance rewrite',count==resources['files_checked'] and preserved['source_role_counts']=={'train':249,'validation':61,'monitored':3} and sha(R/'docs/results/VIEW_ALLOCATION_FINAL_REPORT_20261030.md')=='59de454f46d5f5bda8ae496039df22b7c5693284925102a78c146b0422bd762c' and sha(R/'docs/results/SURVIVAL_ANCHOR_FACTORIAL_FINAL_REPORT_20261030.md')=='4d9ae75b50b3582897e9146e16d24517ec5fff0fd31e5a57872150228d517dec',inventory)
 result={'status':'passed_full_single_pair_evidence_audit','created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(__file__),'checks':checks,'native_frames':frames,'sampling_order':order,'decision':decision,'dose':dose,'actual_update_rows':step_rows,'new_UE_images':18,'new_single_target_gradients':{'2128':4,'1636':4},'J_historical_joint_view_gradients':12,'new_codec_requests':newrequests,'protected_files_verified':count,'shared_texture_success_claim_allowed':False,'near_preservation_claim_allowed':False,'generalization_tested':False,'automatic_expansion_allowed':False,'final6_images_read':0};save(RUN/'single_pair_audit.json',result);print('Passed full18-image,8-gradient,source/target/routing audit.')
if __name__=='__main__':main()
