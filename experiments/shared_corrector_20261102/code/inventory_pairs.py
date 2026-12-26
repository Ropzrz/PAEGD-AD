"""Read-only historical native-pair inventory; no detector scores used for eligibility."""
from pathlib import Path
import collections,datetime,hashlib,json,traceback
R=Path('/data/zhurunze/TACO_Reproduction'); B=R/'experiments/shared_corrector_20261102'
G=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json'
PROFILE='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def main():
 gray=load(G); roles={r['sample_id']:r for r in gray['samples']}
 stages=['sampling_response_20261030','survival_anchor_20261030','view_allocation_20261030','single_view_20261030','ue_feedback_20261030','full_budget_20261031','ue_calibrated_20261031','ue_generalization_20261101']
 stagepaths=[R/'experiments'/s for s in stages]
 codec={}
 for root in stagepaths:
  for p in sorted(root.rglob('codec_entry_*.json')):
   try:
    e=load(p); h=e['png_sha256']
    if h not in codec and Path(e['png']).is_file():codec[h]={'entry':str(p),'entry_sha256':sha(p),**e}
   except (KeyError,ValueError,OSError):pass
 rows=[]; skipped=[]; seen=set(); plans=0
 for root in stagepaths:
  for planfile in sorted(root.rglob('plan.json')):
   try:
    plan=load(planfile)
    if not isinstance(plan.get('jobs'),list):continue
    plans+=1; statusfile=planfile.parent/'status.json'
    if not statusfile.exists():continue
    state=load(statusfile); results=state.get('results',{})
    for job in plan['jobs']:
     replay=job.get('texture_replay'); label=job.get('label'); sid=job.get('sample_id')
     if not replay or not isinstance(results,dict) or label not in results:continue
     result=results[label]; png=result.get('png'); expected=result.get('sha256',result.get('png_sha256'))
     if not png or png in seen:continue
     seen.add(png); reasons=[]; texture=replay.get('png'); th=replay.get('png_sha256')
     if not Path(png).exists() or sha(png)!=expected:reasons.append('native_missing_or_hash_mismatch')
     if not texture or not Path(texture).exists() or sha(texture)!=th:reasons.append('texture_missing_or_hash_mismatch')
     if plan.get('profile_sha256')!=PROFILE:reasons.append('production_profile_mismatch_or_unbound')
     if state.get('plan_sha256')!=sha(planfile):reasons.append('plan_status_binding_mismatch')
     role=roles.get(sid,{}).get('role','outside_original313')
     inputfiles={}; grayrow=roles.get(sid)
     if grayrow:
      gp=G.parent/grayrow['png'];inputfiles['gray']={'path':str(gp),'sha256':sha(gp)}
      if inputfiles['gray']['sha256']!=grayrow['png_sha256']:reasons.append('gray_hash_mismatch')
     folder=R/'MovieRenders'/str(sid)
     for key,pattern in [('metadata','*.json'),('depth','*Depth*'),('target_mask','*Mask*'),('reference','*rgb*')]:
      fs=sorted(x for x in folder.glob(pattern) if x.is_file())
      if len(fs)==1:inputfiles[key]={'path':str(fs[0]),'sha256':sha(fs[0])}
      else:reasons.append(key+'_missing_or_ambiguous')
     post=planfile.parent/(label+'_post_draw.json');binding=planfile.parent/(label+'_texture_binding.json');editor=planfile.parent/(label+'_editor_result.json')
     native_bindings={}
     for key,p in [('post',post),('binding',binding),('editor',editor)]:
      if p.exists():native_bindings[key]={'path':str(p),'sha256':sha(p)}
      else:reasons.append(key+'_missing')
     if binding.exists():
      b=load(binding)
      if b.get('png_sha256')!=th or b.get('address')!='repeat' or {x['slot'] for x in b.get('bindings',[])}!={0,3}:reasons.append('material_binding_mismatch')
     if editor.exists() and not load(editor).get('native_success'):reasons.append('native_editor_not_successful')
     row={'sample_id':sid,'original_PRN_role':role,'historical_texture_development_stage':root.name,'historical_variant':job.get('variant'),
      'native_png':png,'native_png_sha256':expected,'texture_png':texture,'texture_sha256':th,
      'codec':codec.get(th),'inputs':inputfiles,'native_bindings':native_bindings,
      'plan':str(planfile),'plan_sha256':sha(planfile),'status':str(statusfile),'status_sha256':sha(statusfile),
      'original_status_preserved':state.get('status'),'production_profile_sha256':plan.get('profile_sha256'),
      'technical_exclusion_reasons':reasons,'original_role_allows_fitting':role=='train',
      'correspondence_and_editable_mask_review':'pending_before_training','detector_effect_used_for_selection':False}
     rows.append(row)
   except Exception as e:skipped.append({'plan':str(planfile),'error':str(e)})
 counts=collections.Counter(r['original_PRN_role'] for r in rows)
 clean=[r for r in rows if not r['technical_exclusion_reasons']]
 groups=collections.defaultdict(set)
 for r in clean:
  if r['original_role_allows_fitting']:groups[r['sample_id']].add(r['texture_sha256'])
 summary={'status':'completed_source_inventory_pending_correspondence_codec_and_fit_split_review','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'native_observations':len(rows),'unique_camera_texture_pairs':len({(r['sample_id'],r['texture_sha256']) for r in rows}),
 'unique_cameras':len({r['sample_id'] for r in rows}),'unique_textures':len({r['texture_sha256'] for r in rows}),
 'original_role_observations':dict(counts),'initial_technical_checks_clean':len(clean),
 'train_role_camera_unique_texture_counts':{sid:len(h) for sid,h in sorted(groups.items())},
 'technical_exclusions':dict(collections.Counter(x for r in rows for x in r['technical_exclusion_reasons'])),
 'plans_examined':plans,'plan_read_errors':skipped,'gray_manifest_sha256':sha(G),'source_sha256':sha(__file__),
 'new_UE_frames':0,'GPU_calls':0,'training_started':False,'fit_split_frozen':False,
 'repeat_policy':'same camera and texture repeats remain repeated observations, not additional independent pairs',
 'rows':rows}
 save(B/'data/pair_inventory.json',summary)
 print(json.dumps({k:v for k,v in summary.items() if k!='rows'}),flush=True)
if __name__=='__main__':main()
