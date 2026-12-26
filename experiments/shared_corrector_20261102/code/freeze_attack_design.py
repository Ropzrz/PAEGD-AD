"""Freeze one2560-step design before model selection; no model/UE forward calls."""
from pathlib import Path
import collections,datetime,hashlib,json,random
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 dest=B/'attack_design_freeze.json';assert not dest.exists(),'No design reroll'
 quality=load(B/'training_quality_admission.json');source=load(B/'data/source_review_and_split.json');budget=load(B/'render_budget_freeze.json');old=load(R/'experiments/ue_generalization_20261101/config.json')
 train=sorted({r['sample_id'] for r in source['groups']['fit']} -set(quality['technical_quarantine_ids']))
 assert len(train)==26 and not set(train)&set(budget['development_ids']+budget['test_ids'])
 levels=collections.defaultdict(set)
 for rows in source['groups'].values():
  for r in rows:levels[r['sample_id']].add(r['resident_level'])
 assert all(len(levels[sid])==1 for sid in train+budget['development_ids'])
 rng=random.Random(20261102);order=train[:];rng.shuffle(order);transforms=old['augmentation']['conditions'];assert len(transforms)==8
 choices={sid:[] for sid in train};schedule=[]
 for step in range(1,2561):
  sid=order[(step-1)%26]
  if not choices[sid]:choices[sid]=list(range(8));rng.shuffle(choices[sid])
  schedule.append({'step':step,'sample_id':sid,'transform_index':choices[sid].pop()})
 visits=collections.Counter(r['sample_id'] for r in schedule);assert sorted(visits.values())==[98]*14+[99]*12
 result={'status':'frozen_single_shared_corrector2560_attack_design_before_model_selection','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'training_ids':order,'development_ids':budget['development_ids'],'test_ids':budget['test_ids'],'training_visits':dict(visits),
 'steps':2560,'checkpoints':[640,1280,1920,2560],'actual_codec_request_budget':2564,
 'optimizer':{'name':'Adam','lr_start':.003,'lr_end':.0003,'schedule':'one_global_cosine','betas':[.9,.999],'eps':1e-8,'weight_decay':0,'continuous_state':True},
 'objective':{'original_all_class_weight':1.,'localization_weight':.01,'survival_weight':10.,'safety_probability':.2,'existing_smooth_weight':.1,'existing_smooth_kernel':3,'new_regularizers':[]},
 'texture_box':[0.,1.],'imperceptible_claim':False,'only_initial_texture':budget['initial_texture'],'original_bf':budget['original_bf'],
 'augmentation':transforms,'schedule':schedule,'resident_levels':{s:next(iter(levels[s])) for s in train+budget['development_ids']},
 'sampling_gradient':'actual decoded UE/Oodle mip numerical forward; resident avgpool texture STE and RGB8 STE; frozen PRN/shared corrector autograd; not an exact UE derivative',
 'per_camera_UE_attack_residuals':False,'new_training_UE_images':0,'training_PRN_updates':0,'test_model_training_or_selection_use':False,
 'selection':{'validation_initial_repeats':2,'stable_initial_misses_cannot_reappear':True,'per_view_raw_margin':'.03+max(.01,2*abs(I_r1-I_r2))','candidate_acceptance':'at_least_one_new_vehicle_or_region_success_and_no_protected_clear_or_raw_failures','unique_final_rank':['protected_clear_failure_count','per_view_raw_failure_count','negative_new_region_success_count','negative_new_vehicle_success_count','worst_allclass_raw','mean_allclass_raw','earliest_step'],'confirmation':'one_selected_PNG_reverse_order8; no alternative after failure','failed_confirmation_preserved_and_independent_fixed_test_still_completed':True},
 'engineering_target':{'initial_baseline':'current_stage_I','both_vehicle_and_region_ASR_at_least':.5,'each_initial_eligible_at_least':12,'each_success_azimuth_bins_at_least':4,'each_success_distance_groups_at_least':2,'two_round_confirmation':True,'does_not_claim_statistical_or_cross_scene_success':True},
 'stop':'finite2560 and160-new-native budget, no branch, seed/weight/dose/threshold/camera search; source/nonfinite/geometry/mask/codec failures technical stop',
 'source_bindings':{str(B/'training_quality_admission.json'):sha(B/'training_quality_admission.json'),str(B/'data/source_review_and_split.json'):sha(B/'data/source_review_and_split.json'),str(B/'render_budget_freeze.json'):sha(B/'render_budget_freeze.json'),str(B/'training_source_freeze.json'):sha(B/'training_source_freeze.json')},
 'corrector_selection_not_yet_bound':True,'execution_sources_not_yet_frozen':True,'actual_gradient_preflight_pending':True,'new_test_RGB_reads':0,'source_sha256':sha(__file__)}
 dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['status','training_ids','training_visits','steps','actual_codec_request_budget']}))
if __name__=='__main__':main()
