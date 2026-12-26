"""Prepare original249 role anchors and their exact512 RGB codec inputs; no UE calls."""
from pathlib import Path
import datetime,hashlib,json,sys
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
G=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 out=B/'data/original_training_anchors';out.mkdir(exist_ok=False)
 sys.path.insert(0,str(R/'code'))
 # Resolve file names without importing torch or initializing any model.
 def texture(asset):
  name=asset.replace('\\','/').rstrip('/');base=name.rsplit('/',1)[-1].split('.')[0];cat=name.rsplit('/',2)[-2]
  for folder in [R/'images'/cat,R/'images']:
   for ext in ['.jpg','.jpeg','.png']:
    p=folder/(base+ext)
    if p.is_file():return p
  raise FileNotFoundError(asset)
 source=load(G);assert sha(G)=='6382c5461a4c5c3ef0541fe37640ef9e9699c2c788d6571ee8c5b39471095470'
 rows=[];textures={};bindings={str(G):sha(G),str(Path(__file__)):sha(__file__)}
 def bind(p,h=None):
  digest=sha(p);assert h is None or digest==h,p;bindings[str(p)]=digest;return {'path':str(p),'sha256':digest}
 for row in source['samples']:
  if row['role']!='train':continue
  sid=row['sample_id'];folder=R/'MovieRenders'/sid;meta=folder/('LS_TruckRendering_'+sid+'.json');bind(meta,row['source_metadata_sha256']);info=load(meta)
  tex=texture(info['texture_id']);original=bind(tex)
  temp=out/(sid+'_prepared.png')
  with Image.open(tex) as im:
   im=im.convert('RGB')
   if im.size!=(512,512):im=im.resize((512,512),Image.Resampling.BILINEAR)
   im.save(temp)
  h=sha(temp);dest=out/(h+'.png')
  if dest.exists():assert sha(dest)==h;temp.unlink()
  else:temp.replace(dest)
  textures[h]={'png':str(dest),'png_sha256':h}
  files={'metadata':{'path':str(meta),'sha256':sha(meta)},'gray':bind(G.parent/row['png'],row['png_sha256'])}
  for name,pattern in [('reference','*rgb*'),('target_mask','*Mask*'),('depth','*Depth*')]:
   hits=list(folder.glob(pattern));assert len(hits)==1,(sid,name,hits);files[name]=bind(hits[0],row['reference_sha256'] if name=='reference' else None)
  rows.append({'sample_id':sid,'original_PRN_role':'train','original_texture':original,'prepared_texture_sha256':h,'inputs':files})
 assert len(rows)==249 and len({r['sample_id'] for r in rows})==249
 held=load(B/'data/source_review_and_split.json')['held_out_texture_sha256'];assert not set(textures)&set(held)
 result={'status':'prepared_original249_training_anchor_inputs_pending_actual_codec_and_geometry',
 'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'camera_count':249,'unique_prepared_texture_count':len(textures),
 'textures':textures,'rows':rows,'source_bindings':bindings,'new_UE_frames':0,'GPU_calls':0,
 'validation_or_monitored_in_fitting':False,'heldout_attack_textures_in_original_anchors':False,
 'note':'These are original training-reference anchors, not additional adversarial UE observations. Actual Oodle inputs must be encoded before training.'}
 (B/'data/original_anchor_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ['rows','textures','source_bindings']}))
if __name__=='__main__':main()
