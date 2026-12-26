"""One cached-forward/VJP preflight after the unique6000-step model selection."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,time,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';Q=B/'data/shared_gradient_preflight_queue_status.json'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert not (B/'shared_gradient_preflight_review.json').exists()
 paths=[Path(__file__),B/'code/shared_attack_proxy.py',B/'code/shared_residual.py',B/'attack_design_freeze.json',R/'code/attack_losses.py',R/'code/uv_sampling.py',R/'code/ue_codec_client.py',R/'code/attack_lit_gray_texture.py',R/'experiments/ue_generalization_20261101/code/transforms.py',R/'experiments/ue_generalization_20261101/code/calibration.py',R/'experiments/survival_anchor_20261030/code/two_factor_methods.py']
 bindings={str(p):sha(p) for p in paths};save(B/'data/shared_preflight_launch_source_bindings.json',bindings)
 save(Q,{'status':'waiting_unique_corrector_freeze','pid':os.getpid(),'completion_review_pid':2230113})
 while not (B/'selected_corrector_freeze.json').exists():
  review=load(B/'data/training_completion_review_queue_status.json');assert not review['status'].startswith('failed'),review
  assert 'queue_review_and_freeze_corrector.py' in Path('/proc/2230113/cmdline').read_bytes().decode(),'Specific review handle missing; no re-selection/restart'
  time.sleep(3)
 for p,h in bindings.items():assert sha(p)==h,p
 selected=B/'selected_corrector_freeze.json';frozen=load(selected);assert frozen['training_updates']==6000 and not frozen['new_final_inputs_opened'];bindings[str(selected)]=sha(selected)
 while True:
  snap=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);candidates=[]
  for line in snap.splitlines():
   idx,uuid,free,util=[s.strip() for s in line.split(',')]
   if int(free)>=20000 and int(util)<=5:candidates.append((int(free),int(idx),uuid))
  if candidates:break
  save(Q,{'status':'waiting_idle_GPU_for_real_cached_preflight','pid':os.getpid(),'snapshot':snap});time.sleep(20)
 free,index,uuid=max(candidates);os.environ['CUDA_VISIBLE_DEVICES']=uuid
 OUT=B/('shared_preflight_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_UTC'));OUT.mkdir();(OUT/'candidate_sets').mkdir()
 save(OUT/'gpu_preflight.json',{'snapshot':snap,'physical_index':index,'uuid':uuid,'free_mib':free,'foreign_process_action':'log_only_no_proactive_yield'})
 save(Q,{'status':'running_one_cached_actual_coded_shared_preflight','pid':os.getpid(),'output':str(OUT),'physical_gpu':index})
 import torch
 import torch.nn.functional as F
 import numpy as np
 from PIL import Image
 from ultralytics import YOLO
 sys.path.insert(0,str(R/'code'));sys.path.append(str(R/'experiments/ue_generalization_20261101/code'));sys.path.append(str(R/'experiments/survival_anchor_20261030/code'))
 from shared_attack_proxy import SharedAttackProxy
 from attack_losses import all_class_iop_loss,box_overlap,mask_target_box,letterbox_target,convolutional_smooth_loss
 from transforms import transform,letterbox_mask
 from two_factor_methods import survival_term
 torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 design=load(B/'attack_design_freeze.json');ids=design['training_ids']+design['development_ids'];engine=SharedAttackProxy(selected,ids);detector=YOLO(str(R/'yolov8x.pt')).model.float().cuda().eval().requires_grad_(False)
 old=load(R/'experiments/ue_generalization_20261101/selected_png_freeze.json');I=old['selected_codec_entry'];BF=old['original_bf_codec_entry'];assert load(I)['png_sha256']==design['only_initial_texture']['sha256']
 bindings[str(I)]=sha(I);bindings[str(BF)]=sha(BF);initial=engine.chain(I);original=engine.chain(BF);sets={};targets={};masks={};numeric=[]
 cache=load(B/'input_cache_20261102_023042_UTC/manifest.json');pair_index={(r['sample_id'],r['texture_sha256']):r for r in cache['pairs']}
 with torch.no_grad():
  for sid in ids:
   replay_sha=design['only_initial_texture']['sha256'] if (sid,design['only_initial_texture']['sha256']) in pair_index else design['original_bf']['sha256']
   replay_chain=initial if replay_sha==design['only_initial_texture']['sha256'] else original
   scene=engine.scene(sid,replay_chain[engine.levels[sid]]);ref=pair_index[(sid,replay_sha)];assert sha(ref['cache'])==ref['cache_sha256'];expected=torch.load(ref['cache'],weights_only=True,map_location='cpu')['prn'];delta=(scene['a78_640'].cpu()-expected).abs()*255
   # Existing cross-run PRN replay tolerance, not an efficacy gate.
   maximum=float(delta.max());fraction=float((delta>1e-4).float().mean());assert maximum<=1.001 and fraction<=.001,(sid,'a78 replay drift',maximum,fraction)
   direct=scene['direct_module640'];deployed=scene['corrected640'];numeric.append({'sample_id':sid,'replay_texture_sha256':replay_sha,'a78_replay_max_byte_error':maximum,'a78_replay_changed_fraction':fraction,'deployment_vs_direct_module_mean_abs':float((deployed-direct).abs().mean()),'deployment_vs_direct_module_max_abs':float((deployed-direct).abs().max())})
   path=engine.rows[sid]['inputs']['target_mask']['path']
   with Image.open(path) as im:m=torch.from_numpy(np.array(im.convert('L'),copy=True))[None,None].float()/255
   targets[sid]=letterbox_target(mask_target_box(m),(1080,1920),640).cuda();masks[sid]=letterbox_mask(m.cuda())
   if sid in design['training_ids']:
    sets[sid]={};base=engine.scene(sid,original[engine.levels[sid]])['corrected640']
    for ti,spec in enumerate(design['augmentation']):
     image,target,_=transform(base,targets[sid],masks[sid],spec);raw=detector(image);p=(raw[0] if isinstance(raw,(tuple,list)) else raw)[0].T;xy=p[:,:2];wh=p[:,2:4];boxes=torch.cat((xy-wh/2,xy+wh/2),1);iop,_=box_overlap(boxes,target);candidate=iop>.6;assert candidate.any()
     file=OUT/'candidate_sets'/(sid+'_%d.npy'%ti);np.save(file,candidate.cpu().numpy());sets[sid][str(ti)]={'file':str(file),'sha256':sha(file),'target640':target.tolist(),'candidate_count':int(candidate.sum())}
   save(OUT/'numerical_prefix.json',numeric)
 setsfile=OUT/'candidate_sets_freeze.json';save(setsfile,{'status':'frozen208_BF_actual_coded_shared_proxy_all_class_geometric_candidate_sets','sets':sets,'BF_texture_sha256':design['original_bf']['sha256'],'corrector_selection_sha256':sha(selected),'new_UE_result_reads':0})
 sid=design['training_ids'][0]
 with Image.open(design['only_initial_texture']['png']) as im:a=np.array(im.convert('RGB'),copy=True)
 tex=torch.from_numpy(a.transpose(2,0,1).copy())[None].float().cuda().div(255).requires_grad_(True);level=engine.levels[sid];pool=F.avg_pool2d(tex,2**level) if level else tex;coded=initial[level]+pool-pool.detach()
 # Parentheses preserve numerical mip identity despite floating-point association.
 coded=initial[level]+(pool-pool.detach());assert torch.equal(coded.detach(),initial[level])
 scene=engine.scene(sid,coded);region=engine.camera(sid)[0]['region'].cuda().bool();outside=(scene['corrected_full']*(~region)).sum();outside_grad=torch.autograd.grad(outside,tex,retain_graph=True)[0];assert torch.count_nonzero(outside_grad)==0
 image,target,_=transform(scene['corrected640'],targets[sid],masks[sid],design['augmentation'][0]);raw=detector(image);cls,loc,_,_,_=all_class_iop_loss(raw,target,80,.6,.45);candidate=torch.from_numpy(np.load(sets[sid]['0']['file'])).cuda().bool();loss=cls+.01*loc+10*survival_term(raw,candidate)+.1*convolutional_smooth_loss(tex,3)
 grad=torch.autograd.grad(loss,tex)[0];assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.abs().sum()>0
 engine.unchanged()
 for p,h in bindings.items():assert sha(p)==h,p
 report={'status':'passed_single_actual_coded_shared_forward_fixed_region_and_attack_VJP_preflight','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'output':str(OUT),'physical_gpu':index,'numeric_views':numeric,'candidate_sets':str(setsfile),'candidate_sets_sha256':sha(setsfile),'corrector_selection_sha256':sha(selected),
  'gradient_probe_camera':sid,'objective':float(loss.detach()),'gradient_l2':float(torch.linalg.vector_norm(grad)),'fixed_region_texture_gradient_nonzero_count':int(torch.count_nonzero(outside_grad)),
  'PRN_unchanged':True,'corrector_unchanged':True,'texture_updates':0,'new_UE_frames':0,'new_test_inputs_opened':False,'source_bindings':{**bindings,**engine.bindings},'actual_attack_completed':False}
 save(B/'shared_gradient_preflight_review.json',report);save(Q,{'status':'completed_single_cached_shared_gradient_preflight','pid':os.getpid(),'review_sha256':sha(B/'shared_gradient_preflight_review.json'),'output':str(OUT)})
try:main()
except BaseException:save(Q,{'status':'failed_stopped_no_retry','pid':os.getpid(),'error':traceback.format_exc()});raise
