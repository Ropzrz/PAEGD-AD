"""Exactly6 D-combination gradients and24 finite scene probes; zero UE/codec queries."""
import os,sys,traceback
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';B=R/'experiments/view_allocation_20261030';sys.path.insert(0,str(OLD/'code'))
from feedback_common import load,save,sha,rgb,metrics,projected_step,bounded_quantize,CAMERAS
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
from frozen_d_context import FrozenD,quant
import numpy as np
import torch
from PIL import Image
state={'status':'starting_d_combination_diagnosis','pid':os.getpid(),'physical_gpu':gpu['physical_index'],'gpu_uuid':gpu['uuid'],'source_sha256':sha(__file__),'fresh_gradients':0,'finite_scene_probes':0,'new_UE_images':0,'new_codec_requests':0,'prn_updates':0,'final6_images_read':0,'states':{}}
def persist():save(OUT/'status.json',state)
def main():
 h=FrozenD(OUT);state.update(source_bindings={**h.bindings,str(B/'docs/DIAGNOSTIC_PROTOCOL.md'):sha(B/'docs/DIAGNOSTIC_PROTOCOL.md'),str(Path(__file__)):sha(__file__)},identity=h.identity);persist()
 for name,array,entry in [('initial',h.base,h.initial_entry),('saved_D',rgb(h.d_png).astype(float),h.d_entry)]:
  folder=OUT/name;folder.mkdir();chain=h.decode(entry);pooled=h.pools(array);grads={};record={'rows':[],'probes':{},'texture_sha256':sha(h.cfg['initial_png'] if name=='initial' else h.d_png)};state['states'][name]=record
  for sid in CAMERAS:
   var=h.variable(array);image=h.image(sid,var,chain,pooled,reset_reference=(name=='initial'))
   if name=='initial':
    assert torch.equal(image,h.actual[sid]);state['identity'][sid]['actual_gradient_path_float_identity']=True
   loss,values=h.objective(image,sid);g=torch.autograd.grad(loss,var)[0];a=g[0].detach().cpu().permute(1,2,0).numpy();assert np.isfinite(a).all();grads[sid]=a.astype(float);file=folder/(sid+'_gradient.npy');np.save(file,a);rms=float(np.sqrt(np.mean(a.astype(float)**2)))
   with torch.no_grad():
    b=quant(image);bp=folder/(sid+'_state_proxy.png');Image.fromarray(b).save(bp);u=torch.from_numpy(b).permute(2,0,1)[None].float().to(h.device)/255;_,baseline8=h.objective(u,sid)
   values.update(sample_id=sid,L2=float(np.linalg.norm(a.astype(float))),RMS=rms,gradient_file=str(file),gradient_sha256=sha(file),finite_nonzero_safe=rms>=1e-6,RGB8=baseline8,state_proxy_png=str(bp),state_proxy_sha256=sha(bp));record['rows'].append(values);state['fresh_gradients']+=1;persist();del var,image,loss,g,u;torch.cuda.empty_cache()
  joint=sum(grads.values())/3;norm=float(np.linalg.norm(joint));record['pairwise_cosines']={a:{b:float(np.sum(grads[a]*grads[b])/np.linalg.norm(grads[a])/np.linalg.norm(grads[b])) for b in CAMERAS} for a in CAMERAS}
  for row in record['rows']:
   grad=grads[row['sample_id']];row.update(cos_to_joint=float(np.sum(grad*joint)/np.linalg.norm(grad)/norm),joint_projection_share=float(np.sum(grad*joint)/(3*norm**2)))
  record['boundary']={'block_max_saturated_fraction':float(np.mean(np.abs(array-h.base)>=4-1e-8)),'global_max_saturated_fraction':float(np.mean(np.abs(array-h.origin)>=8-1e-8)),'relative_block':metrics(array,h.base),'relative_global':metrics(array,h.origin)}
  for direction,grad in [('joint',joint),*[(sid,grads[sid]) for sid in CAMERAS]]:
   sigma=float(np.sqrt(np.mean(grad**2)))
   if sigma<1e-6:record['probes'][direction]={'status':'stopped_gradient_below_floor'};continue
   raw=-np.clip(.25*grad/sigma,-1,1);t,detail=projected_step(array,grad,h.base,h.origin);q,qdetail=bounded_quantize(t,h.base,h.origin);delta=t-array;qd=q.astype(float)-array;file=folder/(direction+'_diagnostic_texture.png');Image.fromarray(q).save(file)
   probe={'status':'completed_fixed_probe','step':detail,'quantization':qdetail,'raw_increment':metrics(array+raw,array),'projected_increment':metrics(t,array),'quantized_increment':metrics(q,array),'projection_changed_component_fraction':float(np.mean(np.abs(delta-raw)>1e-8)),'projection_zeroed_component_fraction':float(np.mean((np.abs(raw)>1e-12)&(np.abs(delta)<1e-12))),'projected_to_raw_L2_ratio':float(np.linalg.norm(delta)/np.linalg.norm(raw)),'projected_alignment_cos':float(np.sum(delta*raw)/max(np.linalg.norm(delta)*np.linalg.norm(raw),1e-30)),'directional_derivatives':{sid:{'projected':float(np.sum(g*delta/255)),'quantized':float(np.sum(g*qd/255))} for sid,g in grads.items()},'texture_png':str(file),'texture_sha256':sha(file),'views':{}};record['probes'][direction]=probe
   with torch.no_grad():
    var=h.variable(t).detach()
    for sid in CAMERAS:
     image=h.image(sid,var,chain,pooled);_,continuous=h.objective(image,sid);a=quant(image);p=folder/(direction+'_'+sid+'_proxy.png');Image.fromarray(a).save(p);u=torch.from_numpy(a).permute(2,0,1)[None].float().to(h.device)/255;_,rgb8=h.objective(u,sid)
     # Evaluate actual quantized texture too, using the same frozen residual at this state.
     qvar=h.variable(q.astype(float)).detach();qi=h.image(sid,qvar,chain,pooled);qa=quant(qi);qp=folder/(direction+'_'+sid+'_quant_texture_proxy.png');Image.fromarray(qa).save(qp);qu=torch.from_numpy(qa).permute(2,0,1)[None].float().to(h.device)/255;_,quantmetrics=h.objective(qu,sid)
     baseline=next(r for r in record['rows'] if r['sample_id']==sid);drop=baseline['RGB8']['combination_objective']-quantmetrics['combination_objective'];probe['views'][sid]={'continuous_texture_scene':continuous,'continuous_texture_RGB8_scene':rgb8,'quantized_texture_RGB8_scene':quantmetrics,'continuous_proxy_png':str(p),'continuous_proxy_sha256':sha(p),'quantized_proxy_png':str(qp),'quantized_proxy_sha256':sha(qp),'combo_drop_from_RGB8_state_baseline':drop,'effective_fixed_quantized_direction':drop>=max(.001,1e-4*abs(baseline['RGB8']['combination_objective']))};state['finite_scene_probes']+=1;persist();del image,u,qi,qu,qvar;torch.cuda.empty_cache()
   print(name,direction,flush=True)
  persist()
 h.verify();assert state['fresh_gradients']==6 and state['finite_scene_probes']<=24
 initial=state['states']['initial'];rows={r['sample_id']:r for r in initial['rows']};supported=rows['3365']['joint_projection_share']>=.75 and rows['3365']['RMS']>=3*max(rows[s]['RMS'] for s in ['2128','1636']) and all(r['finite_nonzero_safe'] for r in initial['rows']) and all(initial['probes'][s].get('views',{}).get(s,{}).get('effective_fixed_quantized_direction',False) for s in ['2128','1636'])
 state.update(status='completed_bounded_d_combination_gradient_diagnosis',selected_branch='bounded_scale_normalization' if supported else 'single_view_direction_control',scale_dominance_supported=bool(supported),checkpoint_state_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,source_bindings={**state['source_bindings'],**h.bindings});persist()
if __name__=='__main__':
 try:main()
 except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
