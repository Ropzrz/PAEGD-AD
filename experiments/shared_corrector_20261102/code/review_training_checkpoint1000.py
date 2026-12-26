"""Read-only first1000 execution/role/optimizer review, not model selection."""
from pathlib import Path
import collections,datetime,hashlib,json,math,time
import torch
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';O=B/'training_20261102_025516_UTC'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def main():
 # Evaluation file is emitted only after the immutable checkpoint was fully saved.
 while not (O/'evaluation_1000.json').exists():
  state=load(O/'status.json');assert not state['status'].startswith('failed')
  assert 'run_shared_training.py' in Path('/proc/2220380/cmdline').read_bytes().decode(),'Specific worker missing; do not restart'
  time.sleep(3)
 proof=load(B/'training_source_freeze.json')
 for p,h in proof['bindings'].items():assert sha(p)==h,p
 data=load(B/'data/source_review_and_split.json');quality=load(B/'training_quality_admission.json');excluded=set(quality['technical_quarantine_ids']);pairs=collections.defaultdict(set)
 for row in data['groups']['fit']:
  if row['sample_id'] not in excluded:pairs[row['sample_id']].add(row['texture_sha256'])
 anchors={r['sample_id'] for r in load(B/'data/original_anchor_manifest.json')['rows']} -excluded
 lines=(O/'updates.jsonl').read_text().splitlines();updates=[json.loads(s) for s in lines[:1000]];assert len(updates)==1000
 visits=collections.Counter();anchorvisits=collections.Counter()
 for step,row in enumerate(updates,1):
  assert row['step']==step and row['appearance_texture_sha256'] in pairs[row['appearance_camera']]
  a,b=row['response_texture_sha256'];assert a!=b and {a,b}<=pairs[row['response_camera']]
  assert row['original_anchor_camera'] in anchors
  assert all(math.isfinite(row[k]) for k in ['loss','appearance','response','original_anchor'])
  assert abs(row['loss']-(row['appearance']+row['response']+.25*row['original_anchor']))<1e-6
  visits[row['appearance_camera']]+=1;anchorvisits[row['original_anchor_camera']]+=1
 p=O/'checkpoint_1000.pt';state=torch.load(p,map_location='cpu',weights_only=True);initial=torch.load(O/'initial_state.pt',map_location='cpu',weights_only=True)
 assert state['step']==1000 and state['source_freeze_sha256']==sha(B/'training_source_freeze.json')
 assert set(state['model'])==set(initial) and sum(v.numel() for v in state['model'].values())==4707
 assert all(torch.isfinite(v).all() for v in state['model'].values());changed=[k for k in initial if not torch.equal(initial[k],state['model'][k])];assert changed
 adam=[int(v['step']) for v in state['optimizer']['state'].values()];assert adam and set(adam)=={1000}
 result={'status':'passed_actual1000_training_role_three_term_loss_weight_and_Adam_checkpoint_review','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'updates_checked':1000,'appearance_visits':dict(visits),'unique_original_anchors_visited':len(anchorvisits),'Adam_steps':sorted(set(adam)),
 'shared_model_parameter_count':4707,'changed_parameter_tensors':changed,'checkpoint_sha256':sha(p),'initial_state_sha256':sha(O/'initial_state.pt'),
 'training_source_freeze_sha256':sha(B/'training_source_freeze.json'),'quarantined_or_validation_or_monitor_in_fit':False,
 'full6000_or_model_selection_complete':False,'source_sha256':sha(__file__),'new_model_training_GPU_or_UE_calls':0}
 (B/'data/training_checkpoint1000_independent_review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
