"""Hash/production/draw closure and a crossed camera/texture development split."""
from pathlib import Path
import collections,datetime,hashlib,json
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 data=load(B/'data/pair_inventory.json'); sources={};codecs={};accepted=[]; rejected=[]
 def bind(p,h=None):
  p=str(p);v=sha(p);assert h is None or v==h,p;sources[p]=v;return load(p) if p.endswith('.json') else None
 def check_codec(c):
  key=c['png_sha256']
  if key in codecs:return
  entry=bind(c['entry'],c['entry_sha256']);bind(entry['png'],key)
  response=bind(entry['response'],entry['response_sha256']);m=response['metadata']
  assert m['encoder']=='UE5 Oodle Texture' and m['pixel_format']=='PF_DXT1' and m['srgb'] and m['oodle_effort']==20 and m['oodle_rdo']==0
  assert not response['assets_saved'] and len(entry['mips'])==10
  for i,row in enumerate(entry['mips']):
   bind(row['file'],row['sha256']);assert row['width']==row['height']==max(1,512//2**i)
  codecs[key]={'entry':c['entry'],'entry_sha256':c['entry_sha256'],'texture':entry['png']}
 for row in data['rows']:
  if row['original_PRN_role'] not in ['train','validation'] or row['technical_exclusion_reasons'] or not row['codec']:continue
  try:
   check_codec(row['codec']);bind(row['native_png'],row['native_png_sha256'])
   for x in row['inputs'].values():bind(x['path'],x['sha256'])
   plan=bind(row['plan'],row['plan_sha256']);bind(row['status'],row['status_sha256'])
   bound={k:bind(v['path'],v['sha256']) for k,v in row['native_bindings'].items()}
   post=bound['post'];assert post['success'] and not post['assets_saved'] and post['rhi_format']=='PF_DXT1' and post['rhi_srgb_flag']
   width=post['rhi_width'];assert width==post['rhi_height'] and width in [512,256,128,64,32,16,8,4,2,1]
   editor=bound['editor'];assert editor['native_success'] and editor['profile_sha256']==row['production_profile_sha256']
   job=next(j for j in plan['jobs'] if j['sample_id']==row['sample_id'] and j.get('texture_replay',{}).get('png_sha256')==row['texture_sha256'] and Path(row['native_png']).parent.name==j['label'])
   trace=Path(row['plan']).parent/(job['label']+'_draw_trace.jsonl');bind(trace)
   records=[json.loads(s) for s in trace.read_text().splitlines() if s.strip()]
   draws=[x for x in records if x.get('unscaled_view_width')==1920 and x.get('unscaled_view_height')==1080 and not x.get('scene_capture')][-10:]
   assert len(draws)==10
   pos=load(row['inputs']['metadata']['path'])['camera_position']
   for d in draws:
    assert d['rhi_width']==d['rhi_height']==width
    assert all(abs(d[k]-v)<1e-3 for k,v in zip(['origin_x','origin_y','origin_z'],pos))
   accepted.append({**row,'resident_level':(512//width).bit_length()-1,'draw_trace':str(trace),'draw_trace_sha256':sha(trace),
    'source_review':'passed_codec_production_origin_and_bound_inputs','editable_region_geometry_and_visual_correspondence':'pending_fresh_cache_QA'})
  except Exception as e:rejected.append({'native_png':row['native_png'],'reason':str(e),'rule':'technical_source_only_no_detector_score'})
 # Last two complete-budget textures held out globally; no residual training on either.
 held=[load(R/'experiments/ue_generalization_20261101'/f'run_20261101_072013_UTC/block_{n}/checkpoint.json')['png_sha256'] for n in [3,4]]
 groups=collections.defaultdict(list)
 for row in accepted:
  role=row['original_PRN_role'];th=row['texture_sha256']
  key=('fit' if role=='train' and th not in held else 'validation_cross_camera_cross_texture' if role=='validation' and th in held else 'validation_cross_camera' if role=='validation' else 'validation_cross_texture')
  groups[key].append(row)
 fit=groups['fit'];both=groups['validation_cross_camera_cross_texture'];assert fit and both
 assert not {r['sample_id'] for r in fit}&{r['sample_id'] for r in both}
 assert not {r['texture_sha256'] for r in fit}&set(held)
 def counts(rows):return {'observations':len(rows),'camera_texture_pairs':len({(r['sample_id'],r['texture_sha256']) for r in rows}),'cameras':len({r['sample_id'] for r in rows}),'textures':len({r['texture_sha256'] for r in rows})}
 result={'status':'source_closure_passed_split_prepared_pending_editable_geometry_and_actual_visual_QA','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'inventory_sha256':sha(B/'data/pair_inventory.json'),'held_out_texture_sha256':held,
  'counts':{k:counts(v) for k,v in groups.items()},'groups':dict(groups),'technical_rejections':rejected,
  'unique_actual_codec_chains_checked':len(codecs),'source_bindings':sources,'source_sha256':sha(__file__),
  'new_UE_frames':0,'training_started':False,'model_or_detector_calls':0,'minimum_training_supplement_currently_required':0,
  'supplement_note':'existing multi-texture data supports crossed roles subject to geometry/editable/visual review; no acquisition authorized by this inventory',
  'monitored_used_for_fitting_or_selection':False,'repeats_counted_as_independent':False}
 path=B/'data/source_review_and_split.json';assert not path.exists();path.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ['groups','source_bindings']}),flush=True)
if __name__=='__main__':main()
