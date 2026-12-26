"""Independent stage paths, immutable parent interfaces and test-input gates."""
from pathlib import Path
import sys,math
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/ue_calibrated_20261031';PARENT=R/'experiments/full_budget_20261031'
sys.path.insert(0,str(PARENT/'code'))
import common as parent
from common import sha,load,save,admit_gpu,PRN,PRN_SHA,GRAY,SOURCE_PLAN,BASE,PY,OLD,PRE
CFG=load(B/'config.json');OPT=tuple(CFG['development_ids']);FINAL=tuple(load(B/'new_test_ids_freeze.json')['ids']);ALL=OPT+FINAL

def verify_sources():
 for name in ['protocol_freeze.json','execution_source_freeze.json']:
  for path,h in load(B/name)['bindings'].items():assert sha(path)==h,(name,path)
 assert sha(PRN)==PRN_SHA and sha(B/'frozen/initial.png')==CFG['initial_png_sha256']

def test_access_ready(visibility=True):
 s=load(B/'selected_png_freeze.json');assert s['optimization_steps_completed']==960 and sha(s['png'])==s['png_sha256']
 if visibility:assert load(B/'new_test_correspondence_gate.json')['status']=='passed_all6_actual_correspondence_review'

def samples(ids,final_gray=None):
 ids=tuple(ids);assert len(set(ids))==len(ids) and set(ids)<=set(ALL)
 if set(ids)<=set(OPT):return parent.samples(ids)
 assert set(ids)<=set(FINAL) and final_gray;test_access_ready()
 from dataset import TACODataset
 reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.;reader.samples=[];bindings={}
 frozen={row['sample_id']:row for row in load(B/'new_test_ids_freeze.json')['rows']}
 for sid in ids:
  folder=reader.movie_dir/sid;meta=folder/('LS_TruckRendering_'+sid+'.json');assert sha(meta)==frozen[sid]['metadata_sha256'];info=load(meta);files={k:reader._resolve_pass_file(folder,n,sid) for k,n in [('x_ref','rgb'),('x_gray','Gray'),('mask','Mask'),('x_d','Depth')]};assert sha(files['mask'])==frozen[sid]['mask_sha256'];reader.samples.append({'sample_id':sid,'json_path':meta,'info':info,'files':files,'texture_path':reader._resolve_texture(str(info['texture_id']))})
 result={}
 for i,sid in enumerate(ids):
  spec=reader.samples[i];s=reader[i];g=final_gray[sid];assert sha(g['png'])==g['sha256'];s['x_gray']=reader._read_rgb(Path(g['png']));assert s['x_gray'].shape==s['x_ref'].shape==(3,1080,1920);result[sid]=s
  for p in [spec['json_path'],Path(g['png']),*spec['files'].values(),spec['texture_path']]:bindings[str(p)]=sha(p)
 return result,bindings

def lr(step):
 assert 1<=step<=960
 return .0003+(.003-.0003)*.5*(1+math.cos(math.pi*(step-1)/959))
