"""New-stage schedule enforcement around unchanged proven native capture contracts."""
from pathlib import Path
import copy,datetime,hashlib,json,sys
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102';BASE=Path('/data/zhurunze/ue-gray-migration');LEGACY=R/'experiments/ue_generalization_20261101'
sys.path[:0]=[str(R/'code'),str(LEGACY/'code'),str(LEGACY/'code/native_adapter')]
from relocated_sources import source_sha
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')

def prepare(folder,scheduled,texture_paths,schedule_start):
    """scheduled must be the exact next frozen slice; caller persists a cursor."""
    budget=load(B/'render_budget_freeze.json');assert scheduled==budget['new_native_schedule'][schedule_start:schedule_start+len(scheduled)] and scheduled
    freeze=load(B/'attack_source_freeze.json');assert freeze['shared_gradient_preflight_passed']
    for p,h in freeze['bindings'].items():assert source_sha(p)==h,p
    source=load(B/'data/source_review_and_split.json');flat=[r for rows in source['groups'].values() for r in rows]
    template=load(next(r['plan'] for r in flat if r['sample_id']==budget['development_ids'][0]))
    assert template['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
    folder=Path(folder);folder.mkdir(exist_ok=False);jobs=[];bound=copy.deepcopy(template['bound_dependencies']);protected=copy.deepcopy(template.get('protected_asset_sha256',{}))
    for item in scheduled:
        sid=item['sample_id'];condition=item['condition'];png=Path(texture_paths[condition]);label=sid+'_'+condition+'_r'+str(item['repeat'])
        if item['group'].startswith('test'):
            selected=load(B/'selected_texture_freeze.json');assert selected['method_and_corrector_frozen'] and sha(selected['png'])==selected['png_sha256']
            prepared=load(B/'prepared_assets_test.json');assert prepared['final_png_freeze_sha256']==sha(B/'selected_texture_freeze.json')
            if item['group']=='test_texture':
                gate=load(B/'test_correspondence_gate.json');assert gate['all16_valid'] and gate['actual_visual_review_complete']
            namespace=prepared['namespace'];src=BASE/'collection_inputs/queue_2632.utxt';changes=[]
            def replace(x,path=''):
                if isinstance(x,dict):return {k:replace(v,path+'/'+k) for k,v in x.items()}
                if isinstance(x,list):return [replace(v,path+'/'+str(i)) for i,v in enumerate(x)]
                if not isinstance(x,str):return x
                y=x.replace('TACO_LitGray_2632','TACO_LitGray_'+sid).replace('/LS_Gray_2632.LS_Gray_2632','/LS_Gray_'+sid+'.LS_Gray_'+sid)
                if x.endswith(chr(92)+'2632') and 'TACOLitGrayNative' in x:y=x[:-4]+sid
                if y!=x:changes.append(path)
                return y
            utxt=replace(load(src));assert len(changes)==3
            utxt=json.loads(json.dumps(utxt).replace('/Game/TACOReplay/LitGrayNativeSubset_20261027_015744_699396_UTC/',namespace+'/'))
            manifest=folder/('queue_'+sid+'.utxt');save(manifest,utxt);j=copy.deepcopy(template['jobs'][0]);seq=namespace+'/LS_Gray_'+sid+'.LS_Gray_'+sid;materials={str(i):namespace+f'/MI_Neutral_{i}.MI_Neutral_{i}' for i in [0,3]}
            for asset in [seq,*materials.values()]:
                file=Path(template['project']).parent/'Content'/Path(asset.split('.',1)[0].removeprefix('/Game/')).with_suffix('.uasset');protected[str(file)]=sha(file)
            j['texture_replay']['materials']=materials
        else:
            row=next(r for r in flat if r['sample_id']==sid);oldplan=load(row['plan']);original=next(j for j in oldplan['jobs'] if j['label']==Path(row['native_png']).parent.name)
            j=copy.deepcopy(original);manifest=Path(j['manifest']);protected.update(oldplan.get('protected_asset_sha256',{}));bound.update(oldplan['bound_dependencies'])
        j.update(label=label,sample_id=sid,variant=condition,manifest=str(manifest),manifest_sha256=sha(manifest));j.pop('frozen_resident_base_mip',None)
        j['texture_replay'].update(png=str(png),png_sha256=sha(png),transient_namespace='/Game/TACOReplay/LitAttackTransient_SharedCorrector_'+folder.name+'_'+label)
        if 'texture_sha256' in item:assert item['texture_sha256']==sha(png)
        j['observation']['original_replay_sha256']=sha(LEGACY/'code/native_adapter/replay_materials_editor.py');jobs.append(j)
        bound[str(manifest)]=sha(manifest);bound[str(png)]=sha(png);meta=R/'MovieRenders'/sid/('LS_TruckRendering_'+sid+'.json');bound[str(meta)]=sha(meta)
    bound.update(protected);bound.update(freeze['bindings']);bound[str(B/'attack_source_freeze.json')]=sha(B/'attack_source_freeze.json')
    for name in ['selected_texture_freeze.json','test_correspondence_gate.json']:
        if (B/name).exists():bound[str(B/name)]=sha(B/name)
    assert all(source_sha(p)==h for p,h in bound.items())
    plan=copy.deepcopy(template);plan.update(jobs=jobs,bound_dependencies=bound,protected_asset_sha256=protected,purpose='Frozen shared-corrector160-new-native schedule; no automatic retries',new_frame_budget_total=160,current_stage_frames=len(jobs),created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),temporarily_excluded_gpus=[],response_protocol_file=str(B/'attack_design_freeze.json'),response_protocol_sha256=sha(B/'attack_design_freeze.json'))
    for key,file in [('driver_sha256','draw_capture_core.py'),('editor_sha256','ue_draw_probe_editor.py'),('collection_supervisor_sha256','run_draw_capture.py')]:plan[key]=sha(LEGACY/'code/native_adapter'/file)
    plan.update(shared_frozen_schedule_start=schedule_start,shared_frozen_schedule_rows=scheduled,shared_wrapper_source_sha256=sha(__file__))
    save(folder/'plan.json',plan);return folder

def inspect(folder):
    # The legacy inspector is source-bound and performs actual PNG/profile,
    # material binding, last10 draw origin/mip and successful editor checks.
    import native_capture as legacy
    folder=Path(folder);review=legacy.inspect(folder);plan=load(folder/'plan.json');budget=load(B/'render_budget_freeze.json');start=plan['shared_frozen_schedule_start'];scheduled=plan['shared_frozen_schedule_rows'];assert scheduled==budget['new_native_schedule'][start:start+len(scheduled)]
    design=load(B/'attack_design_freeze.json')
    assert len(review['rows'])==len(scheduled)
    for row,item in zip(review['rows'],scheduled):
        assert row['sample_id']==item['sample_id'] and row['condition']==item['condition']
        if row['sample_id'] in design['resident_levels']:assert row['resident_level']==design['resident_levels'][row['sample_id']]
    review.update(shared_schedule_start=start,shared_schedule_members=len(scheduled),shared_wrapper_sha256=sha(__file__),new_native_budget=160)
    save(folder/'shared_contract_review.json',review);return review
