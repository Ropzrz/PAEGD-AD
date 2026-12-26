"""Two fixed D arms; every view gradient retained; no candidate/regime search."""
import os,sys,traceback,shutil
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/view_allocation_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import load,save,sha,rgb,projected_step,bounded_quantize,check_bounds,CAMERAS,LEVELS
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
from frozen_d_context import FrozenD,quant,anchored_image
from allocation_math import aggregate
import torch
import numpy as np
from PIL import Image
state={'status':'starting','mode':job['mode'],'pid':os.getpid(),'physical_gpu':gpu['physical_index'],'source_sha256':sha(__file__),'prn_updates':0,'final6_images_read':0,'groups':{}}
def persist():save(OUT/'status.json',state)
def main():
 h=FrozenD(OUT);freeze=load(B/'experiment_freeze.json');assert all(sha(p)==v for p,v in freeze['source_bindings'].items());state.update(source_bindings=h.bindings,identity=h.identity);persist()
 if job['mode']=='generate':
  chain=h.decode(h.initial_entry);pools=h.pools(h.base)
  for group in ['J','N']:
   folder=OUT/group;folder.mkdir();t=h.base.copy();record={'steps':[],'initial_sha256':sha(h.cfg['initial_png']),'balanced':group=='N','gradient_view_evaluations':0};state['groups'][group]=record
   for step in range(1,5):
    var=h.variable(t);grads={};scores={}
    for sid in CAMERAS:
     image=h.image(sid,var,chain,pools,reset_reference=step==1)
     if step==1:
      assert torch.equal(image,h.actual[sid]);record.setdefault('initial_identity',{})[sid]=True;ref=folder/(sid+'_P0.npz');np.savez_compressed(ref,scene=h.p0[sid][0].cpu().numpy());record.setdefault('references',{})[sid]={'file':str(ref),'sha256':sha(ref)}
     loss,values=h.objective(image,sid);g=torch.autograd.grad(loss,var)[0];a=g[0].detach().cpu().permute(1,2,0).numpy();file=folder/(f'gradient_{step:02d}_'+sid+'.npy');np.save(file,a);grads[sid]=a;values.update(gradient_file=str(file),gradient_sha256=sha(file));scores[sid]=values;record['gradient_view_evaluations']+=1;del image,loss,g
    reference,meta=aggregate(grads,group=='N');joint=torch.zeros_like(var)
    for sid in CAMERAS:
     g=torch.from_numpy(grads[sid].transpose(2,0,1).copy())[None].to(h.device)
     joint+=(g*meta['scales'][sid] if group=='N' else g)/3
    array=joint[0].detach().cpu().permute(1,2,0).numpy();meta['fp32_aggregation_max_error_vs_float64']=float(np.max(np.abs(reference-array)));file=folder/f'joint_gradient_{step:02d}.npy';np.save(file,array);t,detail=projected_step(t,array,h.base,h.origin);detail.update(step=step,views=scores,aggregation=meta,gradient_file=str(file),gradient_sha256=sha(file));record['steps'].append(detail);persist();del var,joint,g;torch.cuda.empty_cache()
   png=folder/'texture.png';array,q=bounded_quantize(t,h.base,h.origin);Image.fromarray(array).save(png);assert check_bounds(array,h.base,h.origin);record.update(texture_png=str(png),texture_sha256=sha(png),quantization=q,gradient_steps=4);persist()
 elif job['mode']=='predict':
  generated=load(job['generation_status']);assert generated['status']=='completed_generate'
  for group in ['J','N']:
   folder=OUT/group;folder.mkdir();source=generated['groups'][group];entry=job['codec_entries'][group];assert load(entry)['png_sha256']==source['texture_sha256'];chain=h.decode(entry);record={'rows':[]};state['groups'][group]=record
   with torch.no_grad():
    for sid in CAMERAS:
     ref=source['references'][sid];assert sha(ref['file'])==ref['sha256'];p0=torch.from_numpy(np.load(ref['file'])['scene'])[None].to(h.device);full=h.full(sid,chain[LEVELS[sid]]);image=anchored_image(full,p0,h.actual[sid],h.contexts[sid]['region']);png=folder/(sid+'_proxy.png');Image.fromarray(quant(image)).save(png);record['rows'].append({'sample_id':sid,'png':str(png),'png_sha256':sha(png),'texture_sha256':source['texture_sha256']});persist()
 else:raise ValueError(job['mode'])
 h.verify();assert all(sha(p)==v for p,v in freeze['source_bindings'].items());state.update(status='completed_'+job['mode'],source_bindings=h.bindings,checkpoint_state_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);persist()
if __name__=='__main__':
 try:main()
 except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
