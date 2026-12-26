"""CPU-only actual schedule, checkpoint, source-plan and codec compatibility review."""
from pathlib import Path
import ast,collections,hashlib,json
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';OLD=R/'experiments/ue_generalization_20261101'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())

def main():
 import shared_native_capture
 import native_capture
 replay=OLD/'code/native_adapter/replay_materials_editor.py';tree=ast.parse(replay.read_text());guards={}
 for node in ast.walk(tree):
  if isinstance(node,ast.If) and len(node.body)==1 and isinstance(node.body[0],ast.Raise):
   error=node.body[0].exc
   if isinstance(error,ast.Call) and error.args and isinstance(error.args[0],ast.Constant):guards[error.args[0].value]=compile(ast.Expression(node.test),str(replay),'eval')
 namespace='/Game/TACOReplay/LitAttackTransient_SharedCorrector_contract_check'
 assert not eval(guards['Replay import must use a dedicated new namespace'],{'namespace':namespace})
 for slot in ['0','3']:
  asset='/Game/TACOReplay/LitGrayNativeSharedCorrector_20261102_Test/MI_Neutral_'+slot+'.MI_Neutral_'+slot
  assert not eval(guards['Only dedicated gray-sequence MIs may be changed transiently'],{'asset':asset,'slot':slot})
 d=load(B/'attack_design_freeze.json');b=load(B/'render_budget_freeze.json');s=load(B/'selected_corrector_freeze.json');review=load(B/'data/training_completion_independent_review.json')
 assert s['training_updates']==6000 and sha(s['selected']['checkpoint'])==s['selected']['checkpoint_sha256']
 sequence=[r for r in b['new_native_schedule'] if r['group']=='development_baseline']
 counts=[len(sequence)]
 for step in [640,1280,1920,2560]:
  rows=[r for r in b['new_native_schedule'] if r['group']=='development_checkpoint' and r['step']==step];assert [r['sample_id'] for r in rows]==b['development_ids'];sequence+=rows;counts.append(len(rows))
 confirm=[r for r in b['new_native_schedule'] if r['group']=='development_unique_confirmation'];assert [r['sample_id'] for r in confirm]==list(reversed(b['development_ids']));sequence+=confirm;counts.append(len(confirm))
 gray=[r for r in b['new_native_schedule'] if r['group']=='test_gray'];assert [r['sample_id'] for r in gray]==b['test_ids'];sequence+=gray;counts.append(len(gray))
 for c,rep in [('BF',1),('I',1),('F',1),('F',2),('BF',2),('I',2)]:
  rows=[r for r in b['new_native_schedule'] if r['group']=='test_texture' and r['condition']==c and r['repeat']==rep];assert [r['sample_id'] for r in rows]==(b['test_ids'] if rep==1 else list(reversed(b['test_ids'])));sequence+=rows;counts.append(len(rows))
 assert sequence==b['new_native_schedule'] and len(sequence)==b['new_native_budget']==160
 assert len(d['schedule'])==2560 and len(d['training_ids'])==26 and len(set(d['training_ids']))==26
 assert not set(d['training_ids'])&set(d['development_ids']+d['test_ids'])
 for i,row in enumerate(d['schedule'],1):assert row['step']==i and row['sample_id'] in d['training_ids'] and 0<=row['transform_index']<8
 assert d['only_initial_texture']['sha256']==b['initial_texture']['sha256']==sha(d['only_initial_texture']['png'])
 src=load(B/'data/source_review_and_split.json');flat=[r for group in src['groups'].values() for r in group];plans=[]
 for sid in b['development_ids']:
  row=next(r for r in flat if r['sample_id']==sid);plan=load(row['plan']);j=next(j for j in plan['jobs'] if j['label']==Path(row['native_png']).parent.name)
  assert j['sample_id']==sid and set(j['texture_replay']['materials'])=={'0','3'} and sha(j['manifest'])==j['manifest_sha256']
  for slot,asset in j['texture_replay']['materials'].items():assert not eval(guards['Only dedicated gray-sequence MIs may be changed transiently'],{'asset':asset,'slot':slot})
  assert Path(plan['project']).is_file() and plan['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
  plans.append({'sample_id':sid,'plan':row['plan'],'sha256':sha(row['plan']),'label':j['label'],'manifest_sha256':sha(j['manifest'])})
 for r in b['reused_baselines']:assert sha(r['native_png'])==r['native_png_sha256'] and sha(r['source_plan'])==r['source_plan_sha256']
 initial=load(OLD/'selected_png_freeze.json');codec=[]
 for field,expected in [('selected_codec_entry',b['initial_texture']['sha256']),('original_bf_codec_entry',b['original_bf']['sha256'])]:
  entry=load(initial[field]);assert entry['png_sha256']==expected and len(entry['mips'])==10
  for mip in entry['mips']:assert sha(mip['file'])==mip['sha256']
  codec.append({'entry':initial[field],'sha256':sha(initial[field]),'mips_verified':10})
 assert not (B/'selected_texture_freeze.json').exists() and not (B/'test_context_manifest.json').exists()
 result={'status':'passed_CPU_actual_execution_contracts_not_GPU_or_UE_execution','actual_shared_and_legacy_native_imports':True,'schedule_counts':counts,'new_native_total':160,'reused_native_verified':24,'steps':2560,'train_camera_visits':dict(collections.Counter(r['sample_id'] for r in d['schedule'])),'development_plan_compatibility':plans,'initial_codec_entries':codec,'corrector_selection_sha256':sha(B/'selected_corrector_freeze.json'),'training_review_sha256':sha(B/'data/training_completion_independent_review.json'),'new_test_RGB_gray_depth_reads':0,'GPU_model_calls':0,'new_native_frames':0,'source_sha256':sha(__file__)}
 (B/'data/shared_execution_contract_review.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:result[k] for k in ['status','schedule_counts','new_native_total','reused_native_verified','steps']}))
if __name__=='__main__':main()
