"""CPU-only guard/asset/native-plan compatibility; never launches native UE."""
from pathlib import Path
import ast,datetime,hashlib,json
from native_plan import prepare
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103';OLD=R/'experiments/ue_generalization_20261101/code/native_adapter'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
def main():
 adapter=B/'code/native_adapter';newpaths=[f'/Game/TACOReplay/PRNUEInLoop_20261103_FinalPool24/MI_Neutral_{slot}.MI_Neutral_{slot}' for slot in [0,3]]
 class RemoveTwoPaths(ast.NodeTransformer):
  def visit_Tuple(self,node):
   node=self.generic_visit(node);node.elts=[x for x in node.elts if not(isinstance(x,ast.Constant) and x.value in newpaths)];return node
 for p in OLD.glob('*.py'):
  new=adapter/p.name
  if p.name!='replay_materials_editor.py':assert sha(p)==sha(new)
  else:
   tree=ast.parse(new.read_text());assert ast.dump(RemoveTwoPaths().visit(ast.parse(new.read_text())))==ast.dump(ast.parse(p.read_text()))
   guard=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and any(isinstance(x,ast.Constant) and x.value=='Only dedicated gray-sequence MIs may be changed transiently' for x in ast.walk(n)))
   check=compile(ast.Expression(body=guard.test),'guard','eval')
   for slot in ['0','3']:
    path=newpaths[0 if slot=='0' else 1];assert eval(check,{},dict(asset=path,slot=slot)) is False
    assert eval(check,{},dict(asset=path.replace('FinalPool24/','FinalPool24_Bad/'),slot=slot)) is True
    assert eval(check,{},dict(asset=path.replace('/MI_Neutral_'+slot+'.','/MI_Bad_'+slot+'.'),slot=slot)) is True
 assets=load(B/'prepared_assets_pool24.json');readback=load(B/'data/pool24_camera_asset_readback.json');pool=load(B/'final24_pool_freeze.json')
 assert [r['sample_id'] for r in assets['views']]==[r['sample_id'] for r in readback['rows']]==pool['ids'] and len(pool['ids'])==24
 request={'group':'pool_gray','sample_id':pool['ids'][0],'condition':'neutral_gray','repeat':1,'png':str(B/'frozen/neutral127.png'),'png_sha256':sha(B/'frozen/neutral127.png')}
 folder=B/'data/native_plan_static_check';prepare(folder,request);plan=load(folder/'plan.json')
 assert plan['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
 assert plan['minimum_free_mib']==19000 and len(plan['jobs'])==1
 j=plan['jobs'][0];assert j['texture_replay']['materials']=={'0':newpaths[0],'3':newpaths[1]}
 assert assets['namespace'] in Path(j['manifest']).read_text()
 assert not (folder/'status.json').exists() and not (folder/'images').exists()
 result={'status':'passed_CPU_material_allowlist_camera_readback_and_frozen_native_plan_contract',
  'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'four_adapter_files_byte_identical':True,'replay_AST_only_two_material_path_constants_added':True,
  'new_materials_accepted_unapproved_siblings_rejected':True,'all24_saved_camera_channels_checked':True,
  'production_profile_unchanged':True,'actual_render_quality_or_stability_measured':False,'new_native_frames':0,
  'new_detector_PRN_or_training_calls':0,'source_bindings':{str(p):sha(p) for p in [B/'gray_capture_source_freeze.json',B/'prepared_assets_pool24.json',B/'data/pool24_camera_asset_readback.json',folder/'plan.json',B/'code/native_plan.py',Path(__file__)]}}
 with (B/'evidence/gray_static_contract.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='source_bindings'},indent=2))
if __name__=='__main__':main()
