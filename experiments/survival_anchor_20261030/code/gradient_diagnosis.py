"""Initial cached and final accepted per-view original-loss gradient diagnosis."""
import os,sys,json,traceback
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');OLD=R/'experiments/ue_feedback_20261030';NEW=R/'experiments/survival_anchor_20261030'
sys.path[:0]=[str(R/'code'),str(OLD/'code'),str(OLD/'code/native_adapter')]
from feedback_common import CAMERAS,LEVELS,PRN,PRN_SHA,sha,load,save,rgb,admit_gpu,development_samples,projected_step
from relocated_sources import resolve
import numpy as np
OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=False)
state={'status':'admitting_readonly_gradient_diagnosis','pid':os.getpid(),'fresh_view_gradients':0,'prn_updates':0,'new_UE_images':0,'final6_images_read':0,'source_sha256':sha(__file__),'states':{}}
def persist():save(OUT/'status.json',state)
def summarize(gradients,base,initial,actual_delta):
 gs={sid:np.asarray(gradients[sid],dtype=np.float64) for sid in CAMERAS};mean=sum(gs.values())/3;norm=np.sqrt(np.sum(mean*mean));joint,_=projected_step(base,mean,base,initial);dj=(joint-base)/255
 rows=[]
 for sid,g in gs.items():
  own,_=projected_step(base,g,base,initial);di=(own-base)/255;n=np.sqrt(np.sum(g*g))
  rows.append({'sample_id':sid,'L2':float(n),'RMS':float(np.sqrt(np.mean(g*g))),'cos_to_joint':float(np.sum(g*mean)/(n*norm)),'joint_projection_share':float(np.sum(g*mean)/(3*norm*norm)),'joint_bounded_step_directional_derivative':float(np.sum(g*dj)),'own_bounded_step_directional_derivative':float(np.sum(g*di)),'actual_old_PNG_increment_directional_derivative':float(np.sum(g*actual_delta))})
 cos={a:{b:float(np.sum(gs[a]*gs[b])/np.sqrt(np.sum(gs[a]*gs[a])*np.sum(gs[b]*gs[b]))) for b in CAMERAS} for a in CAMERAS}
 assert abs(sum(x['joint_projection_share'] for x in rows)-1)<1e-8
 return {'rows':rows,'pairwise_cosines':cos,'joint_RMS':float(np.sqrt(np.mean(mean*mean))),'joint_L2':float(norm),'gradient_definition':'derivative with respect to normalized RGB texture; actual increments divided by255','interpretation':'Local frozen-proxy sensitivity only, not proof of true UE optimizability.'}
def main():
 run=Path(load(OLD/'feedback_active_launch.json')['output']);initial=rgb(OLD/'initial.png').astype(float);selected=rgb(load(run/'final_texture_freeze.json')['selected_png']).astype(float)
 old=R/'experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC';gen=load(old/'generation_status.json');assert gen['checkpoint_sha256']==PRN_SHA and gen['anchor_sha256']==sha(OLD/'initial.png')
 initial_g={};sources={}
 for sid in CAMERAS:
  row=next(x for x in gen['rows'] if x['sample_id']==sid);p=resolve(row['gradient_file']);assert sha(p)==row['gradient_sha256'];initial_g[sid]=np.load(p);assert initial_g[sid].shape==(512,512,3) and np.isfinite(initial_g[sid]).all();sources[sid]={'file':str(p),'sha256':sha(p),'level':row['level']}
 first=rgb(run/'checkpoint_01/feedback/output/texture.png').astype(float);state['states']['initial']=summarize(initial_g,initial,initial,(first-initial)/255)
 joint=np.load(run/'checkpoint_01/feedback/output/gradient_01.npy').astype(float);mean=sum(np.asarray(g,dtype=float) for g in initial_g.values())/3
 state['initial_cache_sources']=sources;state['joint_cache_comparison']={'cos':float(np.sum(mean*joint)/np.sqrt(np.sum(mean*mean)*np.sum(joint*joint))),'relative_RMS_difference':float(np.sqrt(np.mean((mean-joint)**2))/np.sqrt(np.mean(joint*joint))),'file':str(run/'checkpoint_01/feedback/output/gradient_01.npy'),'sha256':sha(run/'checkpoint_01/feedback/output/gradient_01.npy')};persist()
 gpu=admit_gpu(OUT/'gpu_preflight.json');os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid'];os.environ['PYTHONDONTWRITEBYTECODE']='1'
 import torch
 import torch.nn.functional as F
 from ultralytics import YOLO,__version__
 from renderer import DifferentiableRenderer
 from prn_texture_preserve import load_checkpoint
 from editable_regions import restricted_input,compose_editable
 from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target
 from attack_lit_gray_texture import letterbox_tensor
 from ue_codec_client import decode_bc1
 from uv_sampling import sample_repeat_uv
 from frozen_context import context
 torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert __version__=='8.4.183' and sha(PRN)==PRN_SHA
 device='cuda:0';model=load_checkpoint(PRN,device);model.requires_grad_(False);before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};detector=YOLO(str(R/'yolov8x.pt')).model.float().to(device).eval();detector.requires_grad_(False)
 samples,bound=development_samples();renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
 entry=load(run/'checkpoint_03/feedback_codec/entry.json');assert entry['png_sha256']==load(run/'final_texture_freeze.json')['selected_sha256'];chain={}
 for level in set(LEVELS.values()):
  m=entry['mips'][level];assert sha(m['file'])==m['sha256'];chain[level]=decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(device)
 state.update(status='running_three_final_accepted_view_gradients',physical_gpu=gpu['chosen']['physical_index'],checkpoint_sha256=PRN_SHA,source_bindings={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('frozen_context.py'),OLD/'code/feedback_common.py',NEW/'docs/CACHE_DIAG_PROTOCOL.md',PRN,R/'yolov8x.pt']});persist()
 final_g={}
 for sid in CAMERAS:
  s=samples[sid];c=context(renderer,s);variable=torch.from_numpy(selected.transpose(2,0,1).copy())[None].float().to(device).div_(255).requires_grad_(True);level=LEVELS[sid];pool=F.avg_pool2d(variable,2**level) if level else variable;coded=chain[level]+(pool-pool.detach())
  raw=sample_repeat_uv(coded,c['uv'])[...,0,:].permute(0,3,1,2)*c['alpha'];inp=restricted_input(raw,s['x_ref'][None].to(device),c['region'],c['alpha']);pred=model(inp,s['x_gray'][None].to(device),s['x_d'][None].to(device));scene=compose_editable(pred,s['x_ref'][None].to(device),c['region']);target=letterbox_target(mask_target_box(s['mask']),(1080,1920),640).to(device)
  cls,loc,_,_,_=all_class_iop_loss(detector(letterbox_tensor(scene,640)),target,80,.6,.45);loss=cls+.01*loc;g=torch.autograd.grad(loss,variable)[0];assert torch.isfinite(g).all();a=g[0].detach().cpu().permute(1,2,0).numpy();final_g[sid]=a;file=OUT/(sid+'_selected_gradient.npy');np.save(file,a)
  state.setdefault('fresh_rows',[]).append({'sample_id':sid,'continuous_proxy_loss':float(loss.detach()),'gradient_file':str(file),'gradient_sha256':sha(file),'level':level});state['fresh_view_gradients']+=1;persist();print('gradient',sid,flush=True)
  del c,variable,pool,coded,raw,inp,pred,scene,target,cls,loc,loss,g;torch.cuda.empty_cache()
 rejected=rgb(run/'checkpoint_04/feedback/output/texture.png').astype(float);state['states']['selected']=summarize(final_g,selected,initial,(rejected-selected)/255)
 assert all(torch.equal(v.detach().cpu(),before[k]) for k,v in model.state_dict().items()) and sha(PRN)==PRN_SHA
 assert all(sha(p)==h for p,h in bound.items());assert all(sha(p)==h for p,h in state['source_bindings'].items())
 state.update(status='completed_cross_view_gradient_diagnosis',checkpoint_state_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);persist()
if __name__=='__main__':
 try:main()
 except BaseException:state.update(status='failed_stopped',error=traceback.format_exc());persist();raise
