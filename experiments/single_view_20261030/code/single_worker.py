"""Exactly4 target-only gradients per candidate; no other-view evaluation or search."""
import os,sys,traceback
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';ALLOC=R/'experiments/view_allocation_20261030';B=R/'experiments/single_view_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import load,save,sha,rgb,metrics,projected_step,bounded_quantize,check_bounds,LEVELS
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
from pair_context import FrozenPairD,PAIR,quant,anchored_image
import torch
import numpy as np
from PIL import Image
state={'status':'starting','mode':job['mode'],'pid':os.getpid(),'physical_gpu':gpu['physical_index'],'gpu_uuid':gpu['uuid'],'source_sha256':sha(__file__),'fresh_target_gradients':0,'prn_updates':0,'final6_images_read':0,'near_images_read':0,'targets':{}}
def persist():save(OUT/'status.json',state)
def main():
 h=FrozenPairD(OUT);freeze=load(B/'experiment_freeze.json');assert all(sha(p)==v for p,v in freeze['source_bindings'].items());state.update(source_bindings=h.bindings,identity=h.identity);persist()
 if job['mode']=='generate':
  chain=h.decode(h.initial_entry);pools=h.pools(h.base)
  for sid in PAIR:
   folder=OUT/sid;folder.mkdir();t=h.base.copy();record={'steps':[],'target':sid,'initial_sha256':h.cfg['initial_sha256'],'view_gradient_evaluations':0};state['targets'][sid]=record
   for step in range(1,5):
    var=h.variable(t);image=h.image(sid,var,chain,pools,reset_reference=step==1)
    if step==1:
     assert torch.equal(image,h.actual[sid]);ref=folder/'P0.npz';np.savez_compressed(ref,scene=h.p0[sid][0].cpu().numpy());record['reference']={'file':str(ref),'sha256':sha(ref)};record['initial_float_identity']=True
    loss,values=h.objective(image,sid);g=torch.autograd.grad(loss,var)[0];a=g[0].detach().cpu().permute(1,2,0).numpy();rms=float(np.sqrt(np.mean(a.astype(float)**2)));assert np.isfinite(a).all() and 1e-6<=rms<=1e3;file=folder/f'gradient_{step:02d}.npy';np.save(file,a);t,details=projected_step(t,a,h.base,h.origin);details.update(step=step,target=sid,gradient_file=str(file),gradient_sha256=sha(file),preupdate=values);record['steps'].append(details);record['view_gradient_evaluations']+=1;state['fresh_target_gradients']+=1;persist();del var,image,loss,g;torch.cuda.empty_cache()
   continuous_file=folder/'continuous_texture.npy';np.save(continuous_file,t);array,q=bounded_quantize(t,h.base,h.origin);assert check_bounds(array,h.base,h.origin) and np.any(array.astype(float)!=h.base);png=folder/'texture.png';Image.fromarray(array).save(png)
   record.update(texture_png=str(png),texture_sha256=sha(png),quantization=q,continuous_texture=str(continuous_file),continuous_texture_sha256=sha(continuous_file),gradient_steps=4)
   with torch.no_grad():
    for key,texture in [('continuous_endpoint',t),('quantized_endpoint_initial_codec_residual',array.astype(float))]:
     image=h.image(sid,h.variable(texture).detach(),chain,pools);_,v=h.objective(image,sid);a=quant(image);file=folder/(key+'_proxy.png');Image.fromarray(a).save(file);u=torch.from_numpy(a).permute(2,0,1)[None].float().to(h.device)/255;_,v8=h.objective(u,sid);record[key]={'continuous_scene_metrics':v,'RGB8_scene_metrics':v8,'png':str(file),'png_sha256':sha(file)}
   persist();print('generated target',sid,flush=True)
  assert state['fresh_target_gradients']==8
 elif job['mode']=='predict':
  generated=load(job['generation_status']);assert generated['status']=='completed_generate';precheck=load(B/'feasibility_precheck.json')
  for sid in PAIR:
   folder=OUT/sid;folder.mkdir();record={'states':{}};state['targets'][sid]=record;source=generated['targets'][sid];ref=source['reference'];assert sha(ref['file'])==ref['sha256'];p0=torch.from_numpy(np.load(ref['file'])['scene'])[None].to(h.device)
   entries={'I':job['I_codec_entry'],'J':job['J_codec_entry'],'S':job['S_codec_entries'][sid]};isum=load(entries['I'])['mips'][2]['sha256'];assert load(entries['S'])['mips'][2]['sha256']!=isum,'Zero effective actual encoded mip2 change';initial_array=None
   with torch.no_grad():
    for group in ['I','J','S']:
     entry=entries[group];e=load(entry);expected=source['texture_sha256'] if group=='S' else precheck[group]['sha256'];assert e['png_sha256']==expected;chain=h.decode(entry);full=h.full(sid,chain[2]);image=anchored_image(full,p0,h.actual[sid],h.contexts[sid]['region']);a=quant(image);file=folder/(group+'_actual_codec_proxy.png');Image.fromarray(a).save(file);u=torch.from_numpy(a).permute(2,0,1)[None].float().to(h.device)/255;_,values=h.objective(u,sid)
     if group=='I':initial_array=a.copy();assert np.array_equal(a,quant(h.actual[sid]))
     if group=='S':assert np.any(a!=initial_array),'Zero effective corresponding proxy RGB8 change after real codec'
     record['states'][group]={'sample_id':sid,'method':group,'png':str(file),'png_sha256':sha(file),'texture_sha256':expected,'codec_entry':str(entry),'codec_entry_sha256':sha(entry),'RGB8_combination_metrics':values,'scene_change_vs_I':metrics(a,initial_array),'source_reference_sha256':ref['sha256']};persist()
   print('actual-codec predicted target',sid,flush=True)
 else:raise ValueError(job['mode'])
 h.verify();assert all(sha(p)==v for p,v in freeze['source_bindings'].items());state.update(status='completed_'+job['mode'],source_bindings=h.bindings,checkpoint_state_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);persist()
if __name__=='__main__':
 try:main()
 except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
