"""Prepare exactly F16 after the frozen actual-codec finite sign check passes."""
import os,sys,json,copy,re,subprocess
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import sha,load
def main():
    f=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip());chain=load(f/'codec_proxy_status.json');pred=load(f/'combined_predictions.json');gen=load(f/'combined_generation_status.json')
    assert chain['status']=='completed_stage2_proxy_ready_for_merged_contract_not_native'
    assert pred['status']=='completed_frozen_finite_proxy_predictions' and pred['all_proxy_finite_directions_passed'] and len(pred['rows'])==24
    assert chain['predictions_sha256']==sha(f/'predictions.json') and all(sha(p)==h for p,h in pred['bound_dependencies'].items())
    assert {x['sample_id'] for x in gen['rows']}=={'0007','3365','2128','1636'}
    source=S/'draw_diagnostics/20261030_014424_UTC';template=load(source/'plan.json')
    assert load(source/'status.json')['status']=='completed_awaiting_quality_and_memory_review' and len(load(source/'status.json')['results'])==3
    assert load(source/'draw_visual_pose_review.json')['status']=='completed_actual_three_png_visual_and_pose_review'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out=f/'native';out.mkdir(exist_ok=False)
    bound={**template['bound_dependencies'],**pred['bound_dependencies']}
    for p in [Path(__file__),f/'combined_generation_status.json',f/'combined_predictions.json',f/'codec_proxy_status.json',source/'plan.json',source/'status.json',source/'draw_metadata_review.json',source/'draw_visual_pose_review.json',S/'supplement_response_metrics.py',S/'evaluate_supplement_response.py',S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md',f/'stage2_contract_review.json']:
        bound[str(p)]=sha(p)
    protected=dict(template['protected_asset_sha256']);jobs=[];derived=[]
    for camera in gen['rows']:
        sid=camera['sample_id'];manifest=B/'collection_inputs'/('queue_'+sid+'.utxt')
        if not manifest.exists():manifest=B/'probe_inputs'/('queue_'+sid+'.utxt')
        if not manifest.exists():
            src=B/'collection_inputs/queue_2632.utxt';changes=[]
            def replace(v,path=''):
                if isinstance(v,dict):return {k:replace(a,path+'/'+k) for k,a in v.items()}
                if isinstance(v,list):return [replace(a,path+'/'+str(k)) for k,a in enumerate(v)]
                if not isinstance(v,str):return v
                new=v
                if v=='TACO_LitGray_2632':new='TACO_LitGray_'+sid
                elif v.endswith('/LS_Gray_2632.LS_Gray_2632'):new=v.replace('/LS_Gray_2632.LS_Gray_2632','/LS_Gray_'+sid+'.LS_Gray_'+sid)
                elif v.endswith('\\2632') and 'TACOLitGrayNative' in v:new=v[:-4]+sid
                if new!=v:changes.append({'path':path,'old':v,'new':new})
                return new
            content=replace(load(src));assert len(changes)==3
            mfolder=B/('finite_response_inputs_'+stamp);mfolder.mkdir(exist_ok=True);manifest=mfolder/('queue_'+sid+'.utxt');manifest.write_text(json.dumps(content,indent=2))
            bound[str(src)]=sha(src);derived.append({'sid':sid,'source':str(src),'source_sha256':sha(src),'changes':changes,'manifest':str(manifest),'manifest_sha256':sha(manifest)})
        bound[str(manifest)]=sha(manifest)
        match=re.search(r'Object:(/Game/TACOReplay/[^"\s]+/LS_Gray_'+sid+r'\.LS_Gray_'+sid+r')',manifest.read_text());assert match,sid
        sequence=match.group(1);package=sequence.rsplit('/',1)[0];materials={str(k):package+f'/MI_Neutral_{k}.MI_Neutral_{k}' for k in [0,3]}
        for asset in [sequence,*materials.values()]:
            disk=Path(template['project']).parent/'Content'/Path(asset.split('.',1)[0].removeprefix('/Game/')).with_suffix('.uasset');protected[str(disk)]=sha(disk)
        for variant in ['anchor','descent','ascent','anchor_repeat']:
            png=gen['anchor_png'] if variant in ['anchor','anchor_repeat'] else camera['textures'][variant]['png']
            expected=gen['anchor_sha256'] if variant in ['anchor','anchor_repeat'] else camera['textures'][variant]['png_sha256'];assert sha(png)==expected
            j=copy.deepcopy(template['jobs'][0]);label=sid+'_'+variant
            j.update(label=label,sample_id=sid,variant=variant,manifest='../'+manifest.parent.name+'/'+manifest.name,manifest_sha256=sha(manifest),frozen_resident_base_mip=camera['level'])
            j['texture_replay'].update(png=png,png_sha256=expected,materials=materials,transient_namespace='/Game/TACOReplay/LitAttackTransient_FiniteResident_'+stamp+'_'+label)
            jobs.append(j);bound[png]=expected
    derivedfile=out/'manifest_derivation.json';derivedfile.write_text(json.dumps(derived,indent=2));bound[str(derivedfile)]=sha(derivedfile)
    bound.update(protected);assert all(sha(p)==h for p,h in bound.items())
    plan={**template,'jobs':jobs,'protected_asset_sha256':protected,'bound_dependencies':bound,'temporarily_excluded_gpus':[],
        'purpose':'User staged supplement: fixed1/255 F16; one development and three independent cameras; same-PNG repeat. No optimization.',
        'response_protocol_file':str(S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md'),'response_protocol_sha256':sha(S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md'),
        'control_identity_file':str(f/'combined_generation_status.json'),'control_identity_sha256':sha(f/'combined_generation_status.json'),
        'method_manifest':str(f/'merged_method_manifest.json'),'method_manifest_sha256':sha(f/'merged_method_manifest.json'),'predictions_file':str(f/'combined_predictions.json'),
        'created_utc':datetime.now(timezone.utc).isoformat(),'new_frame_budget_total':19,'previous_stage_frames':3,'current_stage_frames':16,'new_final_holdout_images_read':0}
    (out/'plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps({'folder':str(out),'frames':16,'launched':False}))
    if '--launch' in sys.argv:
        with (out/'supervisor.log').open('x') as log:
            p=subprocess.Popen([sys.executable,'-u',str(S/'run_draw_capture.py'),'--plan-dir',str(out)],cwd=S,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (out/'launch_supervisor.json').write_text(json.dumps({'pid':p.pid,'detached':True,'plan_sha256':sha(out/'plan.json')}));print('supervisor_pid',p.pid)
if __name__=='__main__':main()
