"""One6000-update shared corrector run, gated by frozen job and actual data QA."""
from pathlib import Path
import collections,datetime,functools,hashlib,itertools,json,math,os,random,sys,traceback
B=Path('/data/zhurunze/TACO_Reproduction/experiments/shared_corrector_20261102');R=B.parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 job=load(sys.argv[1]);freeze=load(job['source_freeze'])
 for p,h in freeze['bindings'].items():assert sha(p)==h,p
 assert freeze['training_updates']==6000 and freeze['seed']==20261102
 quality=load(job['quality_admission']);assert quality['all_training_data_QA_complete'] and quality['original_anchor_QA_complete']
 assert quality['validation_or_monitored_used_in_fit'] is False
 gpu=load(job['gpu_preflight']);os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
 import torch
 import torch.nn.functional as F
 import numpy as np
 from PIL import Image
 from ultralytics import YOLO,__version__
 assert __version__=='8.4.183'
 from shared_residual import SharedResidual
 from corrector_losses import masked_charbonnier,response_loss,three_term_objective
 O=Path(job['output']);O.mkdir(exist_ok=False);state={'status':'initializing_single_shared_training','pid':os.getpid(),'steps_completed':0,'physical_gpu':gpu['physical_index'],'new_UE_frames':0,'PRN_updates':0};save(O/'status.json',state)
 torch.set_num_threads(4);torch.manual_seed(20261102);torch.cuda.manual_seed_all(20261102);rng=random.Random(20261102);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 device='cuda:0';model=SharedResidual().to(device);assert sum(p.numel() for p in model.parameters())==4707
 initial=O/'initial_state.pt';torch.save(model.state_dict(),initial)
 optimizer=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0)
 cache=load(Path(job['pair_cache'])/'manifest.json');anchors=load(Path(job['anchor_cache'])/'manifest.json');source=load(B/'data/source_review_and_split.json')
 excluded=set(quality['technical_quarantine_ids']);fit=collections.defaultdict(list);validation=collections.defaultdict(list)
 for row in cache['pairs']:
  if row['sample_id'] in excluded:continue
  if row['corrector_role']=='fit':
   assert cache['cameras'][row['sample_id']]['original_PRN_role']=='train';fit[row['sample_id']].append(row)
  else:validation[row['corrector_role']].append(row)
 anchor_rows=[r for r in anchors['rows'] if r['sample_id'] not in excluded];assert all(r['original_PRN_role']=='train' for r in anchor_rows)
 assert len(anchor_rows)==quality['anchor_fit_count'] and sum(map(len,fit.values()))==quality['adversarial_fit_pair_count']
 ids=sorted(fit);response_ids=[sid for sid in ids if len(fit[sid])>=2]
 held=set(source['held_out_texture_sha256']);assert all(r['texture_sha256'] not in held for rs in fit.values() for r in rs)
 assert not set(ids)&{r['sample_id'] for r in validation['validation_cross_camera_cross_texture']}
 used={};bindings=freeze['bindings']
 @functools.lru_cache(maxsize=12)
 def tensor_file(path,h):
  assert sha(path)==h,path;used[path]=h;return torch.load(path,map_location='cpu',weights_only=True)
 def pair(row,repeat=None):
  p=tensor_file(row['cache'],row['cache_sha256']);cam=cache['cameras'][row['sample_id']];c=tensor_file(cam['file'],cam['sha256'])
  return {**p,**c,'target':p['targets'][repeat:repeat+1] if repeat is not None else p['targets'].mean(0,keepdim=True)}
 def anchor(row):return tensor_file(row['cache'],row['cache_sha256'])
 def crop_xy(data):
  ys,xs=torch.where(data['editable'][0,0]>.5);k=rng.randrange(len(ys));return max(0,min(384,int(ys[k])-128)),max(0,min(384,int(xs[k])-128))
 def move(data,xy=None):
  result={}
  for k in ['coded_render','prn','gray','depth','editable','target']:
   t=data[k]
   if xy is not None:y,x=xy;t=t[:,:,y:y+256,x:x+256]
   result[k]=t.to(device)
  result['resident_scale']=torch.full_like(result['editable'],float(data['resident_scale']))
  return result
 def forward(d):
  p=model(*(d[k] for k in ['coded_render','prn','gray','depth','editable','resident_scale']))
  fixed=(d['editable']==0).expand_as(p);assert torch.equal(p[fixed],d['prn'][fixed])
  return p
 detector=YOLO(str(R/'yolov8x.pt')).model.float().to(device).eval();detector.requires_grad_(False)
 target_boxes={}
 for rows in source['groups'].values():
  for row in rows:
   sid=row['sample_id']
   if sid in target_boxes:continue
   with Image.open(row['inputs']['target_mask']['path']) as im:m=np.array(im.convert('L'))>127
   yy,xx=np.where(m);assert len(xx);target_boxes[sid]=torch.tensor([xx.min()/3,yy.min()/3+140,(xx.max()+1)/3,(yy.max()+1)/3+140],device=device)
 def quantize(t):return (t.clamp(0,1)*255).round()/255
 @torch.no_grad()
 def scores(image,sid):
  raw=detector(quantize(image));p=raw[0] if isinstance(raw,(tuple,list)) else raw;p=p[0];assert p.shape[0]==84
  xy=p[:2].T;wh=p[2:4].T;lo=xy-wh/2;hi=xy+wh/2;box=target_boxes[sid]
  inter=(torch.minimum(hi,box[2:])-torch.maximum(lo,box[:2])).clamp_min(0).prod(1);iop=inter/wh.prod(1).clamp_min(1e-8);keep=iop>.6
  return [float(p[4:][[2,5,7]][:,keep].max()) if keep.any() else 0.,float(p[4:,keep].max()) if keep.any() else 0.]
 native_scores={};baseline_scores={}
 @torch.no_grad()
 def evaluate(step):
  model.eval();report={};rank=None
  for group,rows in validation.items():
   per=[];responses=collections.defaultdict(list)
   for row in rows:
    sid=row['sample_id'];key=sid+'_'+row['texture_sha256'];data=pair(row);d=move(data);p=quantize(forward(d));targets=data['targets'].to(device);mask=d['editable'];denom=mask.sum()*3
    mae=float(((p-targets).abs()*mask).sum()/(denom*len(targets)));base_mae=float(((quantize(d['prn'])-targets).abs()*mask).sum()/(denom*len(targets)))
    if key not in native_scores:native_scores[key]=[scores(t[None],sid) for t in targets]
    if key not in baseline_scores:baseline_scores[key]=scores(d['prn'],sid)
    actual=np.mean(native_scores[key],axis=0);ps=scores(p,sid);bias=[abs(ps[k]-actual[k]) for k in range(2)];basebias=[abs(baseline_scores[key][k]-actual[k]) for k in range(2)]
    per.append({'sample_id':sid,'texture_sha256':row['texture_sha256'],'image_MAE':mae,'a78_image_MAE':base_mae,'predicted_raw_V_S':ps,'UE_raw_V_S_each_repeat':native_scores[key],'absolute_raw_bias_V_S':bias,'a78_absolute_raw_bias_V_S':basebias})
    responses[sid].append((row['texture_sha256'],p.cpu(),targets.mean(0,keepdim=True).cpu(),quantize(d['prn']).cpu(),mask.cpu()))
   response_rows=[]
   for sid,entries in responses.items():
    for a,b in itertools.combinations(entries,2):
     denom=a[4].sum()*3;err=float((((b[1]-a[1])-(b[2]-a[2])).abs()*a[4]).sum()/denom);base=float((((b[3]-a[3])-(b[2]-a[2])).abs()*a[4]).sum()/denom)
     response_rows.append({'sample_id':sid,'texture_sha256_pair':[a[0],b[0]],'response_MAE':err,'a78_response_MAE':base})
   result={'rows':per,'response_rows':response_rows,'mean_image_MAE':float(np.mean([r['image_MAE'] for r in per])),'mean_raw_bias':float(np.mean([r['absolute_raw_bias_V_S'] for r in per])),'mean_response_MAE':float(np.mean([r['response_MAE'] for r in response_rows]))}
   report[group]=result
   if group=='validation_cross_camera_cross_texture':rank=[result['mean_raw_bias'],result['mean_response_MAE'],result['mean_image_MAE'],step]
  preservation=[]
  for row in anchor_rows:
   d=move(anchor(row));p=quantize(forward(d));mask=d['editable'];denom=mask.sum()*3;base=float(((quantize(d['prn'])-d['target']).abs()*mask).sum()/denom);err=float(((p-d['target']).abs()*mask).sum()/denom)
   preservation.append({'sample_id':row['sample_id'],'a78_image_MAE':base,'corrected_image_MAE':err,'regression':err-base})
  report.update(step=step,rank=rank,original_training_preservation=preservation,original_training_mean_regression=float(np.mean([r['regression'] for r in preservation])),original_training_worst_regression=max(r['regression'] for r in preservation),score_contract='GPU_FP32_quantized640_letterbox_preNMS_IoP_gt_point6_raw_bias; diagnostic, not formal attack acceptance',formal_detection_threshold_unchanged=.25)
  file=O/f'evaluation_{step:04d}.json';save(file,report);model.train();return report,file
 evaluate(0);records=[]
 with (O/'updates.jsonl').open('x') as log:
  for step in range(1,6001):
   optimizer.param_groups[0]['lr']=.0001+.0009*.5*(1+math.cos(math.pi*(step-1)/5999));optimizer.zero_grad(set_to_none=True)
   sid=rng.choice(ids);row=rng.choice(fit[sid]);data=pair(row,rng.randrange(row['repeat_observations']));d=move(data,crop_xy(data));p=forward(d)
   rsid=rng.choice(response_ids);ra,rb=rng.sample(fit[rsid],2);assert ra['texture_sha256']!=rb['texture_sha256'];a=pair(ra,rng.randrange(ra['repeat_observations']));b=pair(rb,rng.randrange(rb['repeat_observations']));xy=crop_xy(a);da=move(a,xy);db=move(b,xy)
   response=response_loss(forward(da),forward(db),da['target'],db['target'],da['editable'])
   ar=rng.choice(anchor_rows);ad=anchor(ar);ad=move(ad,crop_xy(ad));ap=forward(ad)
   loss,parts=three_term_objective(p,d['target'],d['editable'],response,ap,ad['target'],ad['editable']);assert torch.isfinite(loss);loss.backward()
   assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());optimizer.step()
   record={'step':step,'appearance_camera':sid,'appearance_texture_sha256':row['texture_sha256'],'response_camera':rsid,'response_texture_sha256':[ra['texture_sha256'],rb['texture_sha256']],'original_anchor_camera':ar['sample_id'],'loss':float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()}}
   log.write(json.dumps(record)+'\n');log.flush();state.update(status='training_fixed6000_shared_residual',steps_completed=step,last_record=record)
   if step%25==0:save(O/'status.json',state)
   if step in [1000,2000,4000,6000]:
    checkpoint=O/f'checkpoint_{step:04d}.pt';torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'source_freeze_sha256':sha(job['source_freeze'])},checkpoint);result,file=evaluate(step);records.append({'step':step,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'evaluation':str(file),'evaluation_sha256':sha(file),'rank':result['rank']})
 for p,h in bindings.items():assert sha(p)==h,p
 chosen=min(records,key=lambda r:tuple(r['rank']));save(O/'selected_model.json',{'status':'selected_once_after_fixed6000_shared_training','selected':chosen,'all_candidates':records,'initial_state_sha256':sha(initial),'training_updates':6000,'model_selection_not_attack_success':True,'PRN_updates':0,'new_UE_frames':0,'source_freeze_sha256':sha(job['source_freeze'])})
 state.update(status='completed_shared6000_training_and_single_development_selection',selected=chosen);save(O/'status.json',state)
try:main()
except BaseException:
 # Never retry initialization. Preserve any partially created run for diagnosis.
 error=traceback.format_exc();failure=B/'data'/('training_entry_failure_%d.json'%os.getpid());save(failure,{'status':'failed_stopped_no_retry','error':error,'pid':os.getpid(),'job':sys.argv[1:]})
 if len(sys.argv)>1:
  output=Path(load(sys.argv[1])['output']);status=output/'status.json'
  if status.exists():
   state=load(status);state.update(status='failed_stopped_no_retry',error=error);save(status,state)
 raise
