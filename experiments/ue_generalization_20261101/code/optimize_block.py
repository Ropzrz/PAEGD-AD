"""One predeclared640-step block; continuous Adam, actual-codec forward, max calibration."""
from stage_common import *
import os,traceback,json
job=load(sys.argv[1]);OUT=Path(job['output']);OUT.mkdir(exist_ok=False);gpu=load(job['gpu_preflight'])['chosen'];os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
import torch
import torch.nn.functional as F
import numpy as np
from ultralytics import YOLO,__version__
from proxy_engine import ProxyEngine,image_tensor,save_png,pixels
from calibration import calibrated_image,quantize_ste,worst_index,canonical_value
from transforms import transform,letterbox_mask
from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target,convolutional_smooth_loss
from attack_lit_gray_texture import letterbox_tensor
from ue_codec_client import UECodecClient,decode_bc1
sys.path.insert(0,str(PRE/'code'))
from two_factor_methods import survival_term
state={'status':'starting_block','pid':os.getpid(),'physical_gpu':gpu['physical_index'],'block':job['block'],'steps_completed_in_block':0,'new_texture_gradients':0,'codec_requests':0,'prn_updates':0,'source_sha256':sha(__file__)}
def persist():save(OUT/'status.json',state)

def main():
 verify_sources();assert __version__=='8.4.183';block=int(job['block']);assert block in [1,2,3,4];start=(block-1)*640;torch.set_num_threads(4);torch.manual_seed(CFG['seed']);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;device='cuda:0'
 e=ProxyEngine(device);anchors=load(job['anchor_bank'])['anchors'];assert len(anchors)==2;source=load(B/'initial_calibration_sources.json')['anchors'];initial=source[1];anchors=e.prepare_anchor_cache(anchors,OUT/'canonical_anchor_cache');conditions={};targets={};sets={};masks640={};candidate_sets=load(B/'candidate_sets_freeze.json')['sets'];schedule=load(B/'transform_schedule.json')['rows'];input_bindings={str(Path(job['anchor_bank'])):sha(job['anchor_bank'])}
 for sid in OPT:
  conditions[sid]=[];maskpath=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
  from PIL import Image
  with Image.open(maskpath) as im:m=torch.from_numpy(np.array(im.convert('L'),copy=True))[None].float()/255
  targets[sid]=letterbox_target(mask_target_box(m),(1080,1920),640).to(device);masks640[sid]=letterbox_mask(m[None].to(device));sets[sid]={int(k):torch.from_numpy(np.load(v['file'])).to(device).bool() for k,v in candidate_sets[sid].items()}
  for anchor in anchors:
   row=anchor['rows'][sid];pa=image_tensor(row['full_proxy']['png']);assert sha(row['full_proxy']['png'])==row['full_proxy']['png_sha256'];input_bindings[row['full_proxy']['png']]=row['full_proxy']['png_sha256']
   for u in row['native']:
    assert sha(u['png'])==u['png_sha256'] and u['texture_sha256']==anchor['texture_sha256'];input_bindings[u['png']]=u['png_sha256'];conditions[sid].append({'name':anchor['anchor']+'_r'+str(u['repeat']),'anchor_proxy':pa,'actual':image_tensor(u['png']),'anchor_texture_sha256':anchor['texture_sha256'],'actual_png_sha256':u['png_sha256']})
 assert len({len(v) for v in conditions.values()})==1 and len(conditions[OPT[0]])==([3,3,2,2][block-1])
 detector=YOLO(str(R/'yolov8x.pt')).model.float().to(device).eval();detector.requires_grad_(False)
 if block==1:tex=torch.nn.Parameter(image_tensor(B/'frozen/initial.png',device))
 else:
  previous=load(job['previous_checkpoint']);assert previous['step']==start;payload=torch.load(previous['optimizer'],map_location=device,weights_only=True);assert payload['global_step']==start;tex=torch.nn.Parameter(payload['texture'].to(device))
 optimizer=torch.optim.Adam([tex],lr=lr(start+1),betas=(.9,.999),eps=1e-8,weight_decay=0)
 if block>1:optimizer.load_state_dict(payload['optimizer'])
 codec=UECodecClient(job['codec_session'],timeout=600)
 def encode(file):
  codec.encode_png(file);response=codec.last_response;meta=response['metadata'];assert meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['encoder']=='UE5 Oodle Texture' and meta['oodle_effort']==20 and meta['oodle_rdo']==0 and not response['assets_saved'] and len(meta['mips'])==10;chain={};mips=[]
  for i,m in enumerate(meta['mips']):
   assert m['index']==i and m['width']==m['height']==max(1,512//2**i);mips.append({**m,'sha256':sha(m['file'])})
   if i in set(e.levels[s] for s in OPT):chain[i]=decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(device)
  response_file=Path(job['codec_session'])/'responses'/f'{codec.next_id-1:06d}.json';entry=OUT/f'codec_entry_{codec.next_id-1:06d}.json';save(entry,{'png':str(file),'png_sha256':sha(file),'request_id':codec.next_id-1,'response':str(response_file),'response_sha256':sha(response_file),'mips':mips,'cache_hit':response['cache_hit']});state['codec_requests']=codec.next_id;persist();return chain,entry
 def loss_parts(image,sid):
  augmented,target640,mask640=transform(letterbox_tensor(image,640),targets[sid],masks640[sid],CFG['augmentation']['conditions'][current_transform]);assert target640.tolist()==candidate_sets[sid][str(current_transform)]['target640'];raw=detector(augmented);cls,loc,maximum,selected,localized=all_class_iop_loss(raw,target640,80,.6,.45);original=cls+.01*loc;surv=survival_term(raw,sets[sid][current_transform]);return original+10*surv,original,surv
 state.update(status='running_fixed640_robust_calibrated_updates',source_bindings={**input_bindings,**e.bindings},anchor_bank_sha256=sha(job['anchor_bank']),global_start=start);persist()
 with (OUT/'updates.jsonl').open('x') as log:
  for local in range(1,641):
   step=start+local;sid=OPT[(step-1)%32];scheduled=schedule[step-1];assert scheduled['step']==step and scheduled['sample_id']==sid;current_transform=scheduled['transform_index'];optimizer.param_groups[0]['lr']=lr(step);optimizer.zero_grad(set_to_none=True);file=Path(job['codec_session'])/'client_pngs'/f'preupdate_{step:04d}.png';save_png(tex,file);chain,entry=encode(file);loaded=[{**c,'anchor_proxy':c['anchor_proxy'].to(device),'actual':c['actual'].to(device)} for c in conditions[sid]];numeric=[]
   with torch.no_grad():
    full=e.scene(sid,chain[e.levels[sid]],load(entry)['png_sha256'])
    for condition in loaded:
     image=calibrated_image(full,condition['anchor_proxy'],condition['actual'],e.masks[sid].to(device));objective,l0,surv=loss_parts(image,sid);numeric.append({'condition':condition['name'],'objective':float(objective),'original_loss':float(l0),'survival_unweighted':float(surv),'anchor_texture_sha256':condition['anchor_texture_sha256'],'actual_png_sha256':condition['actual_png_sha256']})
   index=worst_index([x['objective'] for x in numeric]);condition=loaded[index];level=e.levels[sid];pooled=F.avg_pool2d(tex,2**level) if level else tex;coded=chain[level]+(pooled-pooled.detach());assert torch.equal(coded.detach(),chain[level]);surrogate_full=e.scene(sid,coded,load(entry)['png_sha256']);full_gradient=canonical_value(surrogate_full,full);image=calibrated_image(full_gradient,condition['anchor_proxy'],condition['actual'],e.masks[sid].to(device));robust,l0,surv=loss_parts(image,sid);assert abs(float(robust.detach())-numeric[index]['objective'])<=1e-4,(step,'Worst numerical/backward branch mismatch');smooth=convolutional_smooth_loss(tex,3);loss=robust+.1*smooth;loss.backward();assert torch.isfinite(loss) and tex.grad is not None and torch.isfinite(tex.grad).all()
   record={'global_step':step,'block':block,'sample_id':sid,'transform_index':current_transform,'transform':CFG['augmentation']['conditions'][current_transform],'lr':lr(step),'conditions':numeric,'worst_index':index,'worst_condition':condition['name'],'objective':float(loss.detach()),'smooth_unweighted':float(smooth.detach()),'gradient_l2':float(torch.linalg.vector_norm(tex.grad)),'gradient_rms':float(torch.sqrt(torch.mean(tex.grad.square()))),'codec_entry':str(entry),'codec_entry_sha256':sha(entry),'actual_coded_forward':True,'max_single_branch_subgradient':True};optimizer.step()
   with torch.no_grad():tex.clamp_(0,1)
   assert torch.isfinite(tex).all();log.write(json.dumps(record)+'\n');log.flush();state.update(steps_completed_in_block=local,new_texture_gradients=local,global_steps_completed=step,last_update=record);persist()
   del full,full_gradient,surrogate_full,image,robust,l0,surv,smooth,loss,chain,loaded,condition,coded,pooled
   if local%32==0:print('block',block,'global_step',step,'objective',record['objective'],flush=True)
 checkpoint=OUT/'checkpoint';checkpoint.mkdir();png=checkpoint/'texture.png';a=save_png(tex,png);optimizer_file=checkpoint/'optimizer.pt';torch.save({'global_step':start+640,'texture':tex.detach().cpu(),'optimizer':optimizer.state_dict(),'execution_source_freeze_sha256':sha(B/'optimization_source_freeze.json')},optimizer_file);chain,entry=encode(png);assert codec.next_id==641
 from official_metrics import Evaluator
 evaluator=Evaluator();full_rows={};initial_full_rows={};bf_rows={};calibrated_rows={};bffolder=checkpoint/'full_proxy_BF';bffolder.mkdir();bf_chain=e.chain(source[0]['codec_entry']);fullfolder=checkpoint/'full_proxy';fullfolder.mkdir();initial_fullfolder=checkpoint/'full_proxy_T0';initial_fullfolder.mkdir();initial_chain=e.chain(initial['codec_entry'])
 with torch.no_grad():
  for sid in OPT:
   scene=e.scene(sid,chain[e.levels[sid]],sha(png));file=fullfolder/(sid+'.png');save_png(scene,file);full_rows[sid]={**evaluator.measure(file,sid),'texture_sha256':sha(png),'actual_codec_entry':str(entry)};calibrated_rows[sid]={};t0=e.scene(sid,initial_chain[e.levels[sid]],CFG['initial_png_sha256']);t0file=initial_fullfolder/(sid+'.png');save_png(t0,t0file);initial_full_rows[sid]={**evaluator.measure(t0file,sid),'texture_sha256':CFG['initial_png_sha256'],'actual_codec_entry':initial['codec_entry']};bffile=bffolder/(sid+'.png');save_png(e.scene(sid,bf_chain[e.levels[sid]],CFG['original_bf_sha256']),bffile);bf_rows[sid]={**evaluator.measure(bffile,sid),'texture_sha256':CFG['original_bf_sha256'],'actual_codec_entry':source[0]['codec_entry']}
   for c in conditions[sid]:
    folder=checkpoint/'calibrated_proxy'/c['name'];folder.mkdir(parents=True,exist_ok=True);calibrated_rows[sid][c['name']]={}
    for label,predicted,texture_sha in [('T0',t0,CFG['initial_png_sha256']),('candidate',scene,sha(png))]:
     f=folder/(sid+'_'+label+'.png');calibrated=calibrated_image(predicted,c['anchor_proxy'].to(device),c['actual'].to(device),e.masks[sid].to(device));save_png(calibrated,f);calibrated_rows[sid][c['name']][label]={**evaluator.measure(f,sid),'texture_sha256':texture_sha,'anchor_texture_sha256':c['anchor_texture_sha256'],'actual_png_sha256':c['actual_png_sha256']}
 e.unchanged();verify_sources();assert all(sha(p)==h for p,h in input_bindings.items());save(checkpoint/'full_proxy_metrics.json',{'rows':full_rows,'initial_rows':initial_full_rows,'original_bf_rows':bf_rows,'legacy_parent_proxy_metrics_preserved_separately':True});save(checkpoint/'calibrated_proxy_metrics.json',{'rows':calibrated_rows,'same_calibration_per_T0_candidate_pair':True,'not_UE_metrics':True});initial_pixels=pixels(image_tensor(B/'frozen/initial.png'));delta=a.astype(float)-initial_pixels.astype(float);info={'step':start+640,'block':block,'png':str(png),'png_sha256':sha(png),'optimizer':str(optimizer_file),'optimizer_sha256':sha(optimizer_file),'codec_entry':str(entry),'codec_entry_sha256':sha(entry),'full_proxy_rows':full_rows,'full_proxy_T0_rows':initial_full_rows,'full_proxy_BF_rows':bf_rows,'canonical_anchor_manifest':str(OUT/'canonical_anchor_cache/manifest.json'),'canonical_anchor_manifest_sha256':sha(OUT/'canonical_anchor_cache/manifest.json'),'calibrated_proxy_metrics':str(checkpoint/'calibrated_proxy_metrics.json'),'calibrated_proxy_metrics_sha256':sha(checkpoint/'calibrated_proxy_metrics.json'),'initial_texture_sha256':CFG['initial_png_sha256'],'rms_from_stage_T0_255':float(np.sqrt(np.mean(delta**2))),'max_from_stage_T0_255':float(np.abs(delta).max()),'source_freeze_sha256':sha(B/'optimization_source_freeze.json')};save(OUT/'checkpoint.json',info);state.update(status='completed_fixed640_block_checkpoint_all_domain_metrics',checkpoint=str(OUT/'checkpoint.json'),checkpoint_sha256=sha(OUT/'checkpoint.json'),PRN_unchanged=True,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20);persist()
try:main()
except BaseException:state.update(status='failed_stopped_no_retry',error=traceback.format_exc());persist();raise
