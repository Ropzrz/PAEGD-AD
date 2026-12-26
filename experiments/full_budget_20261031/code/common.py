"""Isolated full-budget paths, immutable config and restricted image access."""
import sys,math
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/full_budget_20261031';OLD=R/'experiments/ue_feedback_20261030';PRE=R/'experiments/survival_anchor_20261030';BASE=Path('/data/zhurunze/ue-gray-migration');PY='/data/zhurunze/miniforge3-taco/envs/taco/bin/python'
sys.path[:0]=[str(R/'code'),str(OLD/'code'),str(OLD/'code/native_adapter')]
from feedback_common import sha,load,save,admit_gpu,PRN,PRN_SHA,GRAY,SOURCE_PLAN
CFG=load(B/'config.json');OPT=tuple(CFG['optimization_ids']);FINAL=tuple(CFG['final_ids']);ALL=OPT+FINAL

def samples(ids,final_gray=None):
 from dataset import TACODataset
 assert set(ids)<=set(ALL) and len(set(ids))==len(ids)
 if set(ids)&set(FINAL):
  chosen=load(B/'selected_png_freeze.json');assert chosen['optimization_steps_completed']==960 and sha(chosen['png'])==chosen['png_sha256'];assert final_gray
 manifest,plan=load(GRAY),load(SOURCE_PLAN);assert sha(GRAY)=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470';assert manifest['role_counts']=={'train':249,'validation':61,'monitored':3} and len(manifest['samples'])==313 and manifest['source_adaptation_plan_sha256']==sha(SOURCE_PLAN)
 rows={x['sample_id']:x for x in manifest['samples']};reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.;reader.samples=[];binding={str(GRAY):sha(GRAY),str(SOURCE_PLAN):sha(SOURCE_PLAN)}
 for sid in ids:
  folder=reader.movie_dir/sid;meta=folder/('LS_TruckRendering_'+sid+'.json');info=load(meta);files={k:reader._resolve_pass_file(folder,n,sid) for k,n in [('x_ref','rgb'),('x_gray','Gray'),('mask','Mask'),('x_d','Depth')]};reader.samples.append({'sample_id':sid,'json_path':meta,'info':info,'files':files,'texture_path':reader._resolve_texture(str(info['texture_id']))})
 result={}
 for i,sid in enumerate(ids):
  spec=reader.samples[i];s=reader[i]
  if sid in OPT:
   assert sha(spec['json_path'])==rows[sid]['source_metadata_sha256']==plan['dataset_metadata_sha256'][sid];assert sha(spec['files']['x_ref'])==rows[sid]['reference_sha256'];gray=GRAY.parent/rows[sid]['png'];assert sha(gray)==rows[sid]['png_sha256']
  else:
   row=final_gray[sid];gray=Path(row['png']);assert sha(gray)==row['sha256']
  s['x_gray']=reader._read_rgb(gray);assert s['x_gray'].shape==s['x_ref'].shape==(3,1080,1920);result[sid]=s
  for p in [spec['json_path'],gray,*spec['files'].values(),spec['texture_path']]:binding[str(p)]=sha(p)
 return result,binding

def lr(step):
 assert 1<=step<=960
 return .0006+(.006-.0006)*.5*(1+math.cos(math.pi*(step-1)/959))

def metric_key(rows,initial,step):
 assert set(rows)==set(initial)==set(OPT)
 clear=sum(initial[s]['region']['count']>0 and rows[s]['region']['count']==0 for s in OPT)
 return [-clear,max(rows[s]['max_all_candidate'] for s in OPT),sum(rows[s]['max_all_candidate'] for s in OPT)/12,sum(rows[s]['loss'] for s in OPT)/12,step]

def select(checkpoints,initial):
 assert sorted(map(int,checkpoints))==[240,480,960]
 ranks={str(k):metric_key(v,initial,int(k)) for k,v in checkpoints.items()}
 key=min(ranks,key=lambda k:tuple(ranks[k]));return key,ranks
