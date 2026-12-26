"""Exact original data assertions/load path restricted to the two authorized targets."""
from feedback_common import R,GRAY,SOURCE_PLAN,LEVELS,sha,load
PAIR=('2128','1636')
def development_pair_samples():
 # Original manifest and role split remain intact. Only these three PNG sets open.
 from dataset import TACODataset
 assert sha(GRAY)=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
 manifest,plan=load(GRAY),load(SOURCE_PLAN)
 assert manifest['source_adaptation_plan_sha256']==sha(SOURCE_PLAN)
 assert manifest['role_counts']=={'train':249,'validation':61,'monitored':3}
 assert len(manifest['samples'])==313
 rows={x['sample_id']:x for x in manifest['samples']};roles={sid:role for role,ids in plan['sample_ids'].items() for sid in ids}
 reader=TACODataset.__new__(TACODataset);reader.movie_dir=R/'MovieRenders';reader.dtd_raw_dir=R/'images';reader.texture_size=512;reader.ue_units_per_obj_unit=100.;reader.samples=[]
 for sid in PAIR:
  folder=reader.movie_dir/sid;meta=folder/('LS_TruckRendering_'+sid+'.json');info=load(meta)
  files={key:reader._resolve_pass_file(folder,name,sid) for key,name in [('x_ref','rgb'),('x_gray','Gray'),('mask','Mask'),('x_d','Depth')]}
  assert sha(meta)==rows[sid]['source_metadata_sha256']==plan['dataset_metadata_sha256'][sid]
  assert sha(files['x_ref'])==rows[sid]['reference_sha256'] and rows[sid]['role']==roles[sid]
  assert LEVELS[sid]==(0 if float(info['camera_distance'])<1000 else 2)
  reader.samples.append({'sample_id':sid,'json_path':meta,'info':info,'files':files,'texture_path':reader._resolve_texture(str(info['texture_id']))})
 result={};bindings={str(GRAY):sha(GRAY),str(SOURCE_PLAN):sha(SOURCE_PLAN)}
 for i,sid in enumerate(PAIR):
  s=reader[i];gray=(GRAY.parent/rows[sid]['png']).resolve()
  assert gray.is_relative_to(GRAY.parent) and sha(gray)==rows[sid]['png_sha256']
  s['x_gray']=reader._read_rgb(gray);assert s['x_gray'].shape==s['x_ref'].shape
  result[sid]=s
  for p in [reader.samples[i]['json_path'],gray,*reader.samples[i]['files'].values()]:bindings[str(p)]=sha(p)
 return result,bindings
