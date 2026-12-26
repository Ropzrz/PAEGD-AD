"""Freeze one metadata-only design/pool before new images or detector calls.

No UE, GPU, model forward, new RGB, new depth or detection outputs are read.
All historical native plans (including failed/prepared jobs) and original313
are conservatively excluded from the final24 pool.
"""
from pathlib import Path
import collections,datetime,hashlib,json,math
import numpy as np
from PIL import Image
import cv2

R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';PRE=R/'experiments/shared_corrector_20261102'
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 with Path(p).open('x') as f:f.write(json.dumps(d,indent=2)+'\n')
def rank(sid,role):return hashlib.sha256(('prn_ue_loop_20261103:'+role+':'+sid).encode()).hexdigest()

def main():
 assert not (B/'design_freeze.json').exists() and not (B/'final24_pool_freeze.json').exists(),'No reroll'
 upstream=load(PRE/'attack_design_freeze.json');past=load(PRE/'completion_status.json')
 assert past['experiment_completed'] and not past['functional_shared_corrector_route_supported']
 initial={'png':upstream['only_initial_texture']['png'],'png_sha256':upstream['only_initial_texture']['sha256']}
 bf={'png':upstream['original_bf']['png'],'png_sha256':upstream['original_bf']['sha256']}
 assert sha(initial['png'])==initial['png_sha256']=='2d58dc3a8adabdb8161b1d99705cbf979906523e2d7dc3e411ef86b06ca15b04'
 assert sha(bf['png'])==bf['png_sha256']=='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'
 prn=R/'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt'
 assert sha(prn)=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
 assert Image.open(initial['png']).size==(512,512)
 metadata={};bindings={}
 for p in sorted((R/'MovieRenders').glob('*/LS_TruckRendering_*.json')):
  d=load(p);metadata[p.parent.name]=(p,d);bindings[str(p)]=sha(p)
 assert len(metadata)==5000
 # Optimization uses only already admitted old fit cameras; no new render input.
 allowed=sorted(upstream['training_ids']);assert len(allowed)==26
 dev=load(PRE/'render_budget_freeze.json')['development_ids'];assert len(dev)==8
 opt=[]
 while len(opt)<8:
  remaining=[s for s in allowed if s not in opt]
  if not opt:choice=min(remaining,key=lambda s:rank(s,'optimization'))
  else:
   def coverage(s):
    d=metadata[s][1]
    def distance(t):
     p=metadata[t][1];gap=abs((d['camera_azimuth']-p['camera_azimuth']+180)%360-180)/180
     return gap+abs(math.log(d['camera_distance']/p['camera_distance']))*.15
    return min(distance(t) for t in opt)
   choice=min(remaining,key=lambda s:(-coverage(s),rank(s,'optimization')))
  opt.append(choice)
 opt.sort(key=lambda s:(metadata[s][1]['camera_azimuth']%360,rank(s,'optimization')))
 assert not set(opt)&set(dev)
 grayfile=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json';gray=load(grayfile)
 assert sha(grayfile)=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
 excluded={r['sample_id'] for r in gray['samples']};plans={}
 for p in sorted((R/'experiments').rglob('plan.json')):
  if B in p.parents:continue
  d=load(p)
  if not isinstance(d,dict) or not isinstance(d.get('jobs'),list):continue
  ids={str(r['sample_id']).zfill(4) for r in d['jobs'] if isinstance(r,dict) and 'sample_id' in r}
  if ids:excluded.update(ids);plans[str(p)]={'sha256':sha(p),'sample_ids':sorted(ids)}
 for p,key in [(PRE/'new_test_ids_freeze.json','ids'),(PRE/'amendment_01_3530/new_test_ids_freeze.json','ids'),(PRE/'revised_evaluation_15_20261102/new_test_ids_freeze.json','ids'),(R/'experiments/ue_generalization_20261101/split_freeze.json','test'),(R/'experiments/ue_calibrated_20261031/new_test_ids_freeze.json','ids')]:
  assert p.exists(),p
  d=load(p);excluded.update(d[key]);plans[str(p)]={'sha256':sha(p),'sample_ids':d[key]}
 # Earlier six and development branches are excluded even if an archived native
 # plan had an alternative layout. Old313 already includes these in most cases.
 excluded.update(['1377','4010','0437','4904','3043','4161','0007','3365','2128','1636','3101','3530','1678'])
 selected=[];reject=[];maskcache={}
 cells=[(az,dist) for az in range(8) for dist in ['near_800_1500','far_1500_3001']]
 cells += [(az,'far_1500_3001' if az%2==0 else 'near_800_1500') for az in range(8)]
 for az,dist in cells:
  candidates=[s for s,(_,d) in metadata.items() if s not in excluded and s not in selected and int((d['camera_azimuth']%360)//45)==az and ('near_800_1500' if d['camera_distance']<1500 else 'far_1500_3001')==dist and 800<=d['camera_distance']<=3001 and 5<=d['camera_elevation']<=55]
  for sid in sorted(candidates,key=lambda s:rank(s,'final24')):
   p,d=metadata[sid];masks=list(p.parent.glob('LS_TruckRendering.Mask.'+sid+'.*'));assert len(masks)==1
   with Image.open(masks[0]) as im:mask=np.array(im.convert('L'))>=128
   assert mask.shape==(1080,1920);ys,xs=np.where(mask)
   if not len(xs):reject.append({'sample_id':sid,'reason':'empty_mask'});continue
   box=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1];border=min(box[0],box[1],1920-box[2],1080-box[3]);_,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8);largest=float(stats[1:,cv2.CC_STAT_AREA].max()/mask.sum())
   if not(.008<=float(mask.mean())<=.25 and border>=24 and largest>=.95):
    reject.append({'sample_id':sid,'reason':'fixed_mask_visibility','area':float(mask.mean()),'border':border,'largest_component':largest});continue
   maskcache[sid]={'path':str(masks[0]),'sha256':sha(masks[0]),'area_fraction':float(mask.mean()),'bbox':box,'border':border,'largest_component':largest};selected.append(sid);break
  else:raise RuntimeError(('No candidate in frozen geometric cell',az,dist))
 assert len(set(selected))==24 and not set(selected)&excluded and not set(selected)&set(opt+dev)
 rows=[]
 for sid in selected:
  p,d=metadata[sid];rows.append({'sample_id':sid,'metadata':str(p),'metadata_sha256':sha(p),'mask':maskcache[sid],'ranking_sha256':rank(sid,'final24'),'azimuth_bin':int((d['camera_azimuth']%360)//45),'distance_group':'near_800_1500' if d['camera_distance']<1500 else 'far_1500_3001','distance_cm':d['camera_distance'],'elevation':d['camera_elevation']})
 pool={'status':'frozen24_geometry_only_before_new_RGB_gray_or_attack_results','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'ids':selected,'rows':rows,'selection':'Fixed order, uniform technical QA; retain first16 passing, or all passing if fewer16; no pool-external replacement and no outcome-based filtering.','technical_QA':{'geometry_IoU_at_least':.9,'editable_within_original_target_mask':True,'foreground_editable_fraction_strictly_below':.20,'actual_fullframe_ROI_reference_gray_review_required':True,'camera_asset_pose_FOV_readback_required':True,'depth_foreground_diagnostic_not_ground_truth':True,'no_camera_reference_mask_or_threshold_repair':True},'excluded_ids':sorted(excluded),'historical_bindings':plans,'all5000_metadata_bindings':bindings,'mask_geometry_rejections_before_pool':reject,'RGB_reads':0,'new_depth_reads':0,'new_UE_or_detector_calls':0,'world_scope':'same CityStreets fixed truck2250,-12970,-20cm; no cross-position or scene claim','source_sha256':sha(__file__)}
 schedule=[]
 for step in range(1,65):
  i=(step-1)%8;views=[opt[i],opt[(i+4)%8]]
  order=[{'sign':1,'sample_id':views[0]},{'sign':1,'sample_id':views[1]},{'sign':-1,'sample_id':views[1]},{'sign':-1,'sample_id':views[0]}]
  if step%2==0:order=list(reversed(order))
  eta=(2/255)+(8/255-2/255)*.5*(1+math.cos(math.pi*(step-1)/63))
  schedule.append({'step':step,'optimization_ids':views,'query_order':order,'learning_rate':eta})
 sourcefiles=[PRE/'completion_status.json',PRE/'attack_design_freeze.json',PRE/'render_budget_freeze.json',PRE/'data/source_review_and_split.json',PRE/'input_cache_20261102_023042_UTC/manifest.json',grayfile,prn,Path(initial['png']),Path(bf['png']),B/'code/freeze_design_and_pool.py']
 design={'status':'frozen_algorithm_views_budget_before_implementation_source_admission','created_utc':pool['created_utc'],'stage':'PRN_prior_guided_real_UE_in_loop_shared_texture','initial_texture':initial,'original_bf':bf,'frozen_PRN':{'path':str(prn),'sha256':sha(prn)},'existing_correctors_frozen_not_used_for_new_training_or_proxy':True,'optimization_ids':opt,'development_ids':dev,'final_pool_ids':selected,'updates':64,'checkpoints':[16,32,48,64],'seed':20261103,'representation':{'parameter_shape':[1,3,16,16],'dimensions':768,'initial_parameters':'all zero; exact byte identity with fixed I','texture':'RGB8(round255(clamp(I + bilinear(theta,512x512,align_corners=False),0,1)))','coefficient_box':[-1.,1.],'editable_scope':'Only material slots0/3, same region/geometry/scale100/repeatUV; no scene or fixed-part edits'},'optimization':{'query_loss':'maximum raw candidate confidence across all80 classes with box IoP>.6 in original target region; zero if none','prior_loss':'same all80-class strongest-region-candidate confidence on frozen a78 image, no UE attack residual/corrector','direction':'d=RMS_normalize(.75*RMS_normalize(a78 coefficient gradient)+.25*u), u Rademacher from one seeded generator; if finite g RMS<=1e-12 use u','finite_difference':'delta=2/255; symmetric theta+/-delta*d, coefficient/RGB clamp and PNG quantization occur before real UE; effective clipped directions disclosed','update':'theta=clip(theta - eta*sign(mean_UE_plus_loss - mean_UE_minus_loss)*d,-1,1); exact zero difference produces a recorded zero update; no loss-dependent acceptance, weight/dose/seed branches','eta':'one cosine8/255 to2/255 over64 exact steps','two_optimization_views_per_update':True,'UE_images_per_update':4,'PRN_gradient_forward':'actual Oodle BC1/repeat sampling numerical forward, declared mip/RGB8 STE for derivative; not an exact UE derivative','new_regularizers':[],'original_L0_reporting_only':True,'transform_sampling':'identity only; camera pairs and +/- chronological order fully frozen below'},'schedule':schedule,'development':{'baseline_native':'BF and I, each8 views x2 rounds, fresh production frames','candidate_native':'4 frozen checkpoints x8 views x1 round','candidate_proxy':'same PNG at each checkpoint, frozen a78 only','unique_rank':['negative_min(vehicle_BF_corresponding_dual_domain_rate,region_BF_corresponding_dual_domain_rate)','negative_sum(the_same_two_rates)','mean_UE_allclass_max_candidate','earliest_step'],'eligibility':'Each kind baselineBF detectable in PRN and both UE baseline repeats; no denominator => rate undefined/selection rank0 with explicit disclosure','confirmation':'selected PNG only,8 development views reverse order once; all failures preserved, no candidate reselection; final independent evaluation still proceeds'},'final_test':{'count_up_to':16,'technical_selection_before_attack_results':True,'conditions':['BF','I','F'],'native_repeats':2,'proxy':'same PNG frozen a78 deterministic full proxy; no shared corrector or test UE attack inputs','engineering_target':{'comparison':'BF_to_F','corresponding_dual_domain_vehicle_rate':.5,'corresponding_dual_domain_region_rate':.5,'denominator':'Per kind: independent technical-valid views with complete BF/F native repeats, BF detected in frozen PRN AND both native rounds; success requires PRN F clear AND both native F rounds clear','PRN_UE_rates_and_success_sets_separately_reported':True,'initial_misses_excluded':True,'missing_repeats_not_zero':True,'I_to_F_incremental_separately_reported':True}},'formal_detection':{'weights':'yolov8x.pt','ultralytics':'8.4.183','conf':.25,'nms_iou':.45,'imgsz':640,'rect':False,'precision':'FP32','formal_device':'cpu','vehicle_iou_at_least':.5,'vehicle_classes':['car','bus','truck'],'all80_region_iop_strictly_greater':.6},'native_budget':{'optimization_queries':256,'development_baselines':32,'development_candidates':32,'selected_development_confirmation':8,'candidate_pool_gray_max':24,'final_native_max':96,'normal_success_plan_max':448,'successful_native_absolute_cap':480,'technical_recovery_attempts_max':32,'recoveries_per_target_max':1,'recovery_rule':'Only identical PNG/camera/production contract technical failure; log original failure; no score/noise recovery; count every actual PNG and engine start, including technically invalid images','gray_or_final_pool_external_additions':0},'GPU_policy':{'check_before_admission':True,'prefer_idle':True,'admission_and_implementation_rules_pending_source_freeze':True,'runtime_new_foreign_process_action':'log only; never proactively yield or interfere','no_dummy_load':True},'stop':'Identity/config invalid, nonfinite math, exhausted fixed budgets or unrecoverable technical loss of a required query; score fluctuations/poor outcomes do not change algorithm or trigger step approvals; fixed negative result ends route, no automatic expansions','source_bindings':{str(p):sha(p) for p in sourcefiles},'execution_sources_frozen':False,'GPU_model_UE_execution_authorized_only_after_source_and_contract_admission':True,'new_model_training_calls':0,'new_UE_calls':0}
 assert sum(design['native_budget'][k] for k in ['optimization_queries','development_baselines','development_candidates','selected_development_confirmation','candidate_pool_gray_max','final_native_max'])==448
 save(B/'final24_pool_freeze.json',pool);save(B/'design_freeze.json',design)
 print(json.dumps({'status':design['status'],'optimization_ids':opt,'development_ids':dev,'final24_pool':selected,'excluded_id_count':len(excluded),'historical_sources':len(plans),'normal_success_cap':448,'absolute_success_cap':480,'new_RGB_depth_or_UE_reads':0},indent=2))
if __name__=='__main__':main()
