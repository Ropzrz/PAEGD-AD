"""Same-process numerical admission; keeps needed frozen models on the GPU."""
from pathlib import Path
import datetime,hashlib,json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from lowdim import texture
from attack_lit_gray_texture import letterbox_tensor
from attack_losses import box_overlap
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(prior,detector,measure,initial,theta,entry,ids,folder,gpu):
 folder=Path(folder);folder.mkdir(exist_ok=False);assert len(ids)==2 and torch.count_nonzero(theta)==0
 chain=prior.chain(entry);rows=[]
 for sid in ids:
  theta.grad=None;tex=texture(initial,theta);level=prior.levels[sid];pooled=F.avg_pool2d(tex,2**level) if level else tex;coded=chain[level]+(pooled-pooled.detach());assert torch.equal(coded.detach(),chain[level])
  # Export and differentiate the SAME forward. Separate PRN forwards can
  # straddle RGB8 half-integers by a float ULP and change a few saved pixels.
  image=prior.scene(sid,coded)
  png=folder/(sid+'_I_a78.png');Image.fromarray((image[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(png)
  # Identical max80/IoP>.6 objective to A78Prior.loss, on this exact image.
  raw=detector(letterbox_tensor(image,640));v=(raw[0] if isinstance(raw,(tuple,list)) else raw)[0].T;wh=v[:,:4];boxes=torch.cat([wh[:,:2]-wh[:,2:]/2,wh[:,:2]+wh[:,2:]/2],-1);iop,_=box_overlap(boxes,prior.targets[sid]);mask=iop>.6
  loss=v[mask,4:].max() if mask.any() else v[:,4:].sum()*0
  assert torch.isfinite(loss);loss.backward();assert theta.grad is not None and torch.isfinite(theta.grad).all()
  formal=measure.measure(png,sid);error=abs(float(loss.detach())-formal['max_all_candidate']);assert error<=1e-4,(sid,'GPU versus formal same-PNG raw maxAll numerical mismatch',error)
  rows.append({'sample_id':sid,'resident_level':level,'PRN_prior_loss_GPU':float(loss.detach()),'formal_same_PNG_loss_CPU':formal['max_all_candidate'],'absolute_error':error,'gradient_L2':float(torch.linalg.vector_norm(theta.grad)),'gradient_finite':True,'png':str(png),'png_sha256':sha(png),'formal':formal})
  del tex,pooled,coded,image,loss,raw,v,wh,boxes,iop,mask
 prior.unchanged();assert all(p.grad is None for p in detector.parameters()) and torch.count_nonzero(theta)==0;theta.grad=None;del chain;torch.cuda.empty_cache()
 result={'status':'passed_same_process_GPU_actual_coded_I_gradient_and_formal_input_contract','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'rows':rows,'gpu':gpu,'model_weights_unchanged':True,'texture_updates':0,'new_native_images':0,'new_codec_requests':0,'old_initial_entry':str(entry),'old_initial_entry_sha256':sha(entry),'actual_UE_response_or_attack_efficacy_proven':False,'needed_models_remain_on_same_GPU_for_fixed_run':True,'source_sha256':sha(__file__)}
 with (folder/'review.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 return result
