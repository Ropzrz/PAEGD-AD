"""Explicit development-only inputs, provenance, and bounded update arithmetic."""
import hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/ue_feedback_20261030'
CAMERAS=('3365','2128','1636');LEVELS={'3365':0,'2128':2,'1636':2}
PRN=R/'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt'
PRN_SHA='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
GRAY=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'
SOURCE_PLAN=R/'prn_region_adapt/run_20261026_aligned/plan.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,obj):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def rgb(p):
 with Image.open(p) as im:a=np.array(im.convert('RGB'),copy=True)
 assert a.shape==(512,512,3)
 return a
def metrics(a,b):
 d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
 return {'rms_255':float(np.sqrt(np.mean(d*d))),'max_255':float(np.max(np.abs(d)))}
def check_bounds(a,base,initial,tol=1e-7):
 x,y=metrics(a,base),metrics(a,initial)
 return x['rms_255']<=1+tol and x['max_255']<=4+tol and y['rms_255']<=2+tol and y['max_255']<=8+tol
def projected_step(current,gradient,base,initial):
 t=np.asarray(current,dtype=np.float64);g=np.asarray(gradient,dtype=np.float64)
 assert t.shape==g.shape==base.shape==initial.shape==(512,512,3) and np.isfinite(g).all()
 sigma=np.sqrt(np.mean(g*g))
 if sigma<=1e-20:raise ValueError('Zero gradient; no direction search')
 delta=-np.clip(.25*g/sigma,-1,1)
 z=t+delta;lo=np.maximum.reduce([np.zeros_like(t),initial-8.,base-4.]);hi=np.minimum.reduce([np.full_like(t,255.),initial+8.,base+4.])
 for _ in range(64):
  z=np.clip(z,lo,hi)
  for center,radius in [(initial,2.),(base,1.)]:
   d=z-center;n=np.sqrt(np.mean(d*d));z=center+d*min(1.,radius/max(n,1e-30))
  if check_bounds(z,base,initial,1e-10) and z.min()>=-1e-10 and z.max()<=255+1e-10:break
 if not check_bounds(z,base,initial):raise ValueError('Continuous projection failed; stop')
 # Projection is part of the update, and must respect the per-step dose too.
 if metrics(z,t)['rms_255']>.25+1e-6 or metrics(z,t)['max_255']>1+1e-6:
  # Feasible previous t permits deterministic step contraction, never a loss search.
  d=z-t;factor=min(1.,.25/max(metrics(z,t)['rms_255'],1e-30),1/max(metrics(z,t)['max_255'],1e-30));z=t+factor*d
 assert check_bounds(z,base,initial) and np.isfinite(z).all()
 assert metrics(z,t)['rms_255']<=.25+1e-6 and metrics(z,t)['max_255']<=1+1e-6
 return z,{'gradient_rms':float(sigma),'step':metrics(z,t),'relative_block':metrics(z,base),'relative_initial':metrics(z,initial)}
def bounded_quantize(current,base,initial):
 # Only dose feasibility is inspected; no detector, UE, or objective evaluations.
 for k in range(2049):
  factor=.995**k
  a=np.rint(np.clip(initial+factor*(current-initial),0,255)).astype(np.uint8)
  if check_bounds(a,base,initial):return a,{'contraction_toward_initial':factor,'constraint_only_iterations':k,'relative_block':metrics(a,base),'relative_initial':metrics(a,initial)}
 raise ValueError('Quantized bounds unattainable by frozen initial contraction; stop')
def admit_gpu(output,minimum=15500):
 while True:
  p=subprocess.run(['python3','/data/zhurunze/ue-gray-migration/select_ue_guarded_gpu.py','--min-free-mib',str(minimum),'--stable-seconds','20','--exclude-gpus','','--output',str(output)],capture_output=True,text=True)
  if p.returncode==0:
   v=load(output);assert v['chosen']['physical_index'] in range(4);return v
  v=load(output) if Path(output).exists() else {}
  if v.get('status')!='no_idle_candidate':raise RuntimeError(p.stdout+p.stderr)
  time.sleep(30)
def development_samples():
 # Original manifest and role split remain intact. Only these three PNG sets open.
 from dataset import TACODataset
 assert sha(GRAY)=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
 manifest,plan=load(GRAY),load(SOURCE_PLAN)
 assert manifest['source_adaptation_plan_sha256']==sha(SOURCE_PLAN)
 assert manifest['role_counts']=={'train':249,'validation':61,'monitored':3}
 assert len(manifest['samples'])==313
 rows={x['sample_id']:x for x in manifest['samples']};roles={sid:role for role,ids in plan['sample_ids'].items() for sid in ids}
 reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.;reader.samples=[]
 for sid in CAMERAS:
  folder=reader.movie_dir/sid;meta=folder/('LS_TruckRendering_'+sid+'.json');info=load(meta)
  files={key:reader._resolve_pass_file(folder,name,sid) for key,name in [('x_ref','rgb'),('x_gray','Gray'),('mask','Mask'),('x_d','Depth')]}
  assert sha(meta)==rows[sid]['source_metadata_sha256']==plan['dataset_metadata_sha256'][sid]
  assert sha(files['x_ref'])==rows[sid]['reference_sha256'] and rows[sid]['role']==roles[sid]
  assert LEVELS[sid]==(0 if float(info['camera_distance'])<1000 else 2)
  reader.samples.append({'sample_id':sid,'json_path':meta,'info':info,'files':files,'texture_path':reader._resolve_texture(str(info['texture_id']))})
 result={};bindings={str(GRAY):sha(GRAY),str(SOURCE_PLAN):sha(SOURCE_PLAN)}
 for i,sid in enumerate(CAMERAS):
  s=reader[i];gray=(GRAY.parent/rows[sid]['png']).resolve()
  assert gray.is_relative_to(GRAY.parent) and sha(gray)==rows[sid]['png_sha256']
  s['x_gray']=reader._read_rgb(gray);assert s['x_gray'].shape==s['x_ref'].shape
  result[sid]=s
  for p in [reader.samples[i]['json_path'],gray,*reader.samples[i]['files'].values()]:bindings[str(p)]=sha(p)
 return result,bindings
