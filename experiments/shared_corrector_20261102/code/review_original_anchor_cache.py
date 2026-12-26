"""Independent full249-anchor payload/source/codec audit, CPU only."""
from pathlib import Path
import datetime,hashlib,json
import torch
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';O=B/'original_anchor_cache_20261102_023638_UTC';C=B/'original_codec_20261102_023434_UTC'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 m=load(O/'manifest.json');original=load(B/'data/original_anchor_manifest.json');codec=load(C/'manifest.json')
 assert m['PRN_unchanged'] and len(m['rows'])==len(original['rows'])==249
 assert {r['sample_id'] for r in m['rows']}=={r['sample_id'] for r in original['rows']}
 bindings={**m['source_bindings'],**original['source_bindings']}
 for p,h in bindings.items():assert sha(p)==h,p
 assert codec['source_manifest_sha256']==sha(B/'data/original_anchor_manifest.json')
 checked_mips=0;minimum=1.
 for th,spec in codec['entries'].items():
  assert sha(spec['entry'])==spec['entry_sha256'];e=load(spec['entry']);assert sha(e['png'])==e['png_sha256']==th
  assert sha(e['response'])==e['response_sha256'];response=load(e['response']);info=response['metadata'];assert info['encoder']=='UE5 Oodle Texture' and info['pixel_format']=='PF_DXT1' and info['srgb'] and info['oodle_effort']==20 and info['oodle_rdo']==0 and not response['assets_saved']
  assert len(e['mips'])==10
  for i,row in enumerate(e['mips']):assert sha(row['file'])==row['sha256'] and row['width']==row['height']==max(1,512//2**i);checked_mips+=1
 for row in m['rows']:
  assert row['original_PRN_role']=='train' and sha(row['cache'])==row['cache_sha256'] and sha(row['geometry'])==row['geometry_sha256']
  p=torch.load(row['cache'],weights_only=True,map_location='cpu')
  for key in ['coded_render','prn','gray','depth','target']:
   assert p[key].shape==(1,3,640,640) and torch.isfinite(p[key]).all() and p[key].min()>=0 and p[key].max()<=1
  mask=p['editable'];assert mask.shape==(1,1,640,640) and mask.sum()>0 and set(mask.unique().tolist())<={0.,1.}
  assert p['resident_scale']==0.
  minimum=min(minimum,row['geometry_iou'])
 report={'status':'passed_original249_input_sources_actual249_codec2490mips_and_anchor_payload_review','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'original_training_cameras_checked':249,'actual_codec_chains':len(codec['entries']),'mips_checked':checked_mips,'minimum_geometry_iou':minimum,'geometry_below_point9':m['geometry_below_point9'],
 'original_anchor_manifest_sha256':sha(O/'manifest.json'),'original_codec_manifest_sha256':sha(C/'manifest.json'),'original_input_manifest_sha256':sha(B/'data/original_anchor_manifest.json'),'source_sha256':sha(__file__),'PRN_unchanged':True,'original_visual_QA_complete':False,'training_started':False,'new_GPU_or_UE_calls':0,
 'residency_scope':'Actual decoded base mip0 as original-domain supervised anchors, not a claim of measured historic native reference residency'}
 (B/'data/original_anchor_independent_review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
