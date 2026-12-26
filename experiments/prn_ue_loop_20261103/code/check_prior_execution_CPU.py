"""One CPU-only actual-coded I/gradient/input contract on two optimization views."""
from pathlib import Path
import datetime,hashlib,json,os,sys,traceback,resource
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';PRE=R/'experiments/shared_corrector_20261102'
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 os.environ['CUDA_VISIBLE_DEVICES']=''
 for p,h in load(B/'cpu_prior_execution_source_freeze.json')['bindings'].items():assert sha(p)==h,p
 O=Path(sys.argv[1]);O.mkdir(exist_ok=False);state={'pid':os.getpid(),'status':'loading_frozen_a78_CPU_contract','new_native_frames':0,'texture_updates':0};save(O/'status.json',state)
 try:
  import numpy as np
  import torch
  from PIL import Image
  from ultralytics import YOLO,__version__
  from a78_prior_execution import A78Prior
  from official_metrics import Evaluator
  from lowdim import SHAPE,texture
  assert __version__=='8.4.183';torch.set_num_threads(4)
  design=load(B/'design_freeze.json');ids=design['schedule'][0]['optimization_ids'];assert len(ids)==2 and not set(ids)&set(design['final_pool_ids'])
  p=Path(design['initial_texture']['png']);assert sha(p)==design['initial_texture']['png_sha256']
  with Image.open(p) as im:a=np.array(im.convert('RGB'),copy=True)
  initial=torch.from_numpy(a.transpose(2,0,1).copy())[None].float()/255
  prior=A78Prior(ids,device='cpu');detector=YOLO(str(R/'yolov8x.pt')).model.float().cpu().eval().requires_grad_(False);measure=Evaluator()
  entry=Path(load(PRE/'selected_texture_freeze.json')['initial_codec_entry']);assert load(entry)['png_sha256']==sha(p);chain=prior.chain(entry);results=[]
  for sid in ids:
   state.update(status='checking_frozen_I_actual_coded_prior_'+sid);save(O/'status.json',state)
   theta=torch.zeros(SHAPE,requires_grad=True);tex=texture(initial,theta);level=prior.levels[sid];pooled=torch.nn.functional.avg_pool2d(tex,2**level) if level else tex
   # Preserve exact numerical values; use parentheses to prevent cancellation
   # of nonzero decoded values while constructing the STE.
   coded=chain[level]+(pooled-pooled.detach());assert torch.equal(coded.detach(),chain[level])
   with torch.no_grad():image=prior.scene(sid,coded)
   png=O/(sid+'_I_a78.png');Image.fromarray((image[0].permute(1,2,0).numpy()*255).round().astype('uint8')).save(png)
   loss=prior.loss(detector,sid,coded);assert torch.isfinite(loss);loss.backward();g=theta.grad;assert g is not None and torch.isfinite(g).all()
   formal=measure.measure(png,sid);difference=abs(float(loss.detach())-formal['max_all_candidate']);assert difference<=1e-5,(sid,difference)
   assert all(p.grad is None for p in prior.model.parameters()) and all(p.grad is None for p in detector.parameters())
   results.append({'sample_id':sid,'resident_level':level,'I_png_sha256':sha(p),'proxy_png':str(png),'proxy_png_sha256':sha(png),'prior_raw_maxAll':float(loss.detach()),'formal_same_PNG_maxAll':formal['max_all_candidate'],'absolute_difference':difference,'coefficient_gradient_L2':float(torch.linalg.vector_norm(g)),'gradient_finite':True,'actual_UE_direction_response_tested':False,'formal_metrics':formal})
   del image,theta,tex,pooled,coded,loss,g
  prior.unchanged();result={'status':'passed_CPU_actual_coded_I_frozen_a78_gradient_and_formal_PNG_contract','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'views':results,'PRN_state_unchanged':True,'model_parameter_gradients_absent':True,'texture_updates':0,'new_native_frames':0,'new_final_test_inputs_read':0,'PRN_gradient_view_calls':2,'same_PNG_formal_evaluations':2,'GPU_gradient_or_efficacy_admission_proven':False,'peak_process_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'source_bindings':{str(x):sha(x) for x in [B/'cpu_prior_execution_source_freeze.json',entry,p,Path(__file__)]}}
  with (B/'evidence/cpu_prior_execution_contract.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
  state.update(status=result['status'],completed_utc=result['created_utc']);save(O/'status.json',state);print(json.dumps({k:v for k,v in result.items() if k not in ['views','source_bindings']},indent=2))
 except BaseException:state.update(status='failed_CPU_prior_contract',error=traceback.format_exc());save(O/'status.json',state);raise
if __name__=='__main__':main()
