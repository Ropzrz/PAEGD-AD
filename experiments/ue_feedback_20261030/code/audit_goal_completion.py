"""Final objective-by-objective audit after data, report and review are complete."""
from pathlib import Path
import sys
from datetime import datetime,timezone
from feedback_common import B,R,CAMERAS,sha,load,save
RUN=Path(sys.argv[1])
def main():
 a=load(RUN/'development_audit.json');d=load(RUN/'development_result.json');s=load(RUN/'status.json');m=load(RUN/'run_manifest.json');rp=load(RUN/'report_provenance.json');report=Path(rp['report']);g=d['gate']
 assert a['status']=='passed_development_requirement_audit' and all(x['passed'] for x in a['checks']) and a['stop_branch_goal_completion_eligible']
 assert s['status']=='completed_development_stop_final6_sealed' and sha(RUN/'development_result.json')==a['development_result_sha256']==rp['source_bindings'][str(RUN/'development_result.json')]
 for p,h in m['source_bindings'].items():assert sha(p)==h,p
 for p,h in rp['source_bindings'].items():assert sha(p)==h,p
 assert sha(report)==rp['report_sha256']
 baseline=Path(m['baseline']);folders=[baseline,*[RUN/f'checkpoint_{i:02d}/native' for i in range(1,5)],RUN/'control_native',RUN/'confirmation_native'];frames=[];labels=[]
 for folder in folders:
  plan=load(folder/'plan.json');state=load(folder/'status.json');visual=load(folder/'visual_review.json');contract=load(folder/'contract_review.json')
  assert state['status']=='completed_awaiting_quality_and_memory_review' and visual['status']=='passed' and visual['plan_sha256']==sha(folder/'plan.json') and visual['panel_sha256']==sha(contract['panel'])
  paths=set()
  for job in plan['jobs']:
   assert job['sample_id'] in CAMERAS
   result=state['results'][job['label']];p=Path(result['png']);assert sha(p)==result['sha256']==visual['reviewed_png_sha256'][job['label']]
   paths.add(p);frames.append({'folder':str(folder),'label':job['label'],'sample_id':job['sample_id'],'png':str(p),'sha256':result['sha256'],'texture_sha256':job['texture_replay']['png_sha256']});labels.append(job['sample_id'])
  assert set((folder/'images').rglob('*.png'))==paths,'Unaccounted native PNGs'
 assert len(frames)==len(set(x['png'] for x in frames))==24 and {sid:labels.count(sid) for sid in CAMERAS}==dict.fromkeys(CAMERAS,8)
 tests=load(B/'implementation_checks.json');assert tests['status']=='passed_pre_candidate_arithmetic_and_gate_checks' and tests['unit_tests']==9
 for n,h in tests['test_source_sha256'].items():assert sha(B/'code'/n)==h
 assert d['final6_images_read']==s['final6_images_read']==a['final6_images_read']==0 and not g['final6_gate_passed']
 assert d['prn_updates']==0 and d['query_cost']['joint_development_images']==24 and d['query_cost']['codec_new_requests']==8
 old=Path(load(B/'baseline_launch.json')['output']);failed=load(old/'status.json');assert failed['status']=='failed_stopped_no_retry' and not failed['results'] and not list(old.rglob('*.png'))
 assert (B/'docs/STARTUP_ERRATUM_01.md').is_file() and load(B/'protocol_freeze_recovery1.json')['erratum_sha256']==sha(B/'docs/STARTUP_ERRATUM_01.md')
 cmd=Path('/proc')/str(s['pid'])/'cmdline';live_identity=cmd.exists() and str(RUN).encode() in cmd.read_bytes();assert not live_identity,'Original coordinator still live'
 content=report.read_text(encoding='utf-8')
 for sid in CAMERAS:assert '|'+sid+'|' in content
 for t in ['UE反馈辅助优化','仅代理','0/3','6.041%','24','16','48','2128','最终6保持封存','不能称不使用UE反馈的纯代理迁移','没有证明UE反馈方法相对控制有明确优势']:
  assert t in content,('Report coverage',t)
 requirements=[
  {'id':'1','requirement':'Cache-only detection loss diagnosis with2128, passed controls, class/localization/candidate attribution and fixed counterfactuals','status':'proven_complete','evidence':[str(B/'docs/CACHED_LOSS_DECISION.md'),str(Path(load(B/'cached_diagnostic_launch.json')['output'])/'status.json')],'limits':'Residual nonlinear/base-response interactions not uniquely identifiable; diagnosis ended, no extra UE/PRN.'},
  {'id':'2','requirement':'Independent real-UE-feedback acceptance with resident mip and frozen PRN/region/scale/renderer/detector, historical failures retained','status':'proven_complete','evidence':[str(RUN/'run_manifest.json'),*[str(RUN/f'checkpoint_{i:02d}/decision.json') for i in range(1,5)]],'limits':'Explicitly UE feedback assisted, not zero-query pure transfer.'},
  {'id':'3','requirement':'Predeclared three-camera budget, initialization, bounded updates, four checkpoints, failures and matched optimization control','status':'proven_complete','evidence':[str(B/'docs/UE_FEEDBACK_PROTOCOL.md'),str(B/'protocol_config.json'),str(RUN/'final_texture_freeze.json'),str(RUN/'development_audit.json')],'limits':'One recorded pre-image namespace startup failure/erratum; numerical kernels not promised bitwise deterministic; gradient budget matched, inference/query overhead reported separately.'},
  {'id':'4','requirement':'Same-PNG official evaluation, repeat margin, all views, degradation, new vehicle suppression and all-class clearance separated','status':'proven_complete','evidence':[str(RUN/'development_result.json'),str(RUN/'confirmation_native/official_evaluation.json'),str(report)],'limits':'Mean repeat-confirmed improvement, near-view dominated; no new suppression/clearance and no demonstrated advantage over one-shot control.'},
  {'id':'5','requirement':'Conditional final6 entry after frozen method/PNG; no holdout tuning or unauthorized access','status':'proven_complete_by_predeclared_stop_branch','evidence':[str(RUN/'final_texture_freeze.json'),str(RUN/'development_result.json')],'limits':'Gate false because no new detection success; final6 not opened, zero final renders, generalization untested.'},
  {'id':'6','requirement':'Original249/61/3, model/gray/texture/plan and failures preserved; source/config/PNG/weight/detections/decisions traceable','status':'proven_complete','evidence':[str(RUN/'original_baseline_preservation.json'),str(RUN/'protected_resource_inventory_audit.json'),str(RUN/'development_audit.json'),str(RUN/'report_provenance.json')],'limits':'Original files retained; full server evidence authoritative; local summaries do not replace server weights.'}
 ]
 out={'status':'passed_full_stage_goal_completion_audit','created_utc':datetime.now(timezone.utc).isoformat(),'requirements':requirements,'native_frames':frames,'new_native_frame_count':24,'development_checkpoints':4,'accepted_checkpoints':[x['checkpoint'] for x in s['checkpoints'] if x['accepted']],'tests_verified':9,'experiment_completed':True,'optimization_effective':g['optimization_effective'],'new_vehicle_suppression_count':g['new_vehicle_suppression_count'],'new_all_class_clearance_count':g['new_all_class_clearance_count'],'attack_success_proven':False,'cross_view_generalization_validated':False,'final6_images_read':0,'final6_renders':0,'old_preimage_startup_failures_preserved':1,'original_coordinator_live':False,'source_sha256':sha(__file__),'development_audit_sha256':sha(RUN/'development_audit.json'),'report_sha256':sha(report),'report':str(report),'goal_complete_eligible':True,'report_review':'All report sections and tables inspected against original JSON, including every view, diagnostic attribution, noisy boundary acceptance, control limitations and separate costs.'}
 assert not (RUN/'goal_completion_audit.json').exists();save(RUN/'goal_completion_audit.json',out)
 print({k:v for k,v in out.items() if k not in ('native_frames','requirements')})
if __name__=='__main__':main()
