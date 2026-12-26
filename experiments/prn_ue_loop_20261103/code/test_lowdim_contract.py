"""CPU checks: exact I identity, bounded parameterization and actual-UE sign control."""
from pathlib import Path
import datetime,hashlib,json
import numpy as np
from PIL import Image
import torch
from lowdim import SHAPE,texture,direction,queries,feedback_update,learning_rate,rms
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2);design=json.loads((B/'design_freeze.json').read_text());p=Path(design['initial_texture']['png']);assert sha(p)==design['initial_texture']['png_sha256']
 with Image.open(p) as im:a=np.array(im.convert('RGB'),copy=True)
 initial=torch.from_numpy(a.transpose(2,0,1).copy())[None].float()/255;theta=torch.zeros(SHAPE)
 assert np.array_equal((texture(initial,theta)[0].permute(1,2,0)*255).round().byte().numpy(),a)
 gradient=torch.arange(768,dtype=torch.float32).reshape(SHAPE)-384
 d=direction(gradient,torch.Generator().manual_seed(20261103));d2=direction(gradient,torch.Generator().manual_seed(20261103));assert torch.equal(d,d2) and abs(float(rms(d))-1)<1e-6
 plus,minus=queries(theta,d);assert not torch.equal(texture(initial,plus),texture(initial,minus))
 # Synthetic, independent linear UE loss. Reverse its sign while keeping the
 # PRN-derived direction fixed: the actual UE differences MUST reverse update.
 updated,record=feedback_update(theta,d,[.6,.7],[.4,.5],1)
 reversed_update,reversed_record=feedback_update(theta,d,[.4,.5],[.6,.7],1)
 assert torch.allclose(updated,-reversed_update) and float((updated*d).mean())<0 and float((reversed_update*d).mean())>0
 zero,zero_record=feedback_update(theta,d,[.5,.5],[.5,.5],1);assert torch.equal(zero,theta) and zero_record['zero_update']
 extreme=torch.full(SHAPE,1.);bounded,_=feedback_update(extreme,d,[.2,.1],[.6,.7],64);assert bool(((bounded>=-1)&(bounded<=1)).all())
 assert learning_rate(1)==8/255 and learning_rate(64)==2/255
 fallback=direction(torch.zeros(SHAPE),torch.Generator().manual_seed(20261103));assert torch.isfinite(fallback).all() and float(rms(fallback))==1
 result={'status':'passed_CPU_lowdim_identity_bounds_and_real_feedback_sign_contract',
  'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'initial_I_byte_identical':True,
  'parameter_dimensions':768,'seed_reproducible':True,'UE_loss_difference_reverses_actual_update':True,
  'zero_difference_is_logged_zero_update':True,'coefficient_and_RGB_bounds_checked':True,
  'test_scope':'Pure optimizer arithmetic and one fixed initial PNG; not a PRN/UE efficacy result or GPU gradient admission.',
  'new_UE_frames':0,'new_PRN_detector_or_training_calls':0,
  'source_bindings':{str(x):sha(x) for x in [B/'design_freeze.json',B/'code/lowdim.py',Path(__file__),p]}}
 with (B/'evidence/lowdim_CPU_contract.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='source_bindings'},indent=2))
if __name__=='__main__':main()
