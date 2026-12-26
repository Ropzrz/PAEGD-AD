"""Freeze stage D three anchor draws; no sampling correction or attack."""
import os,sys,copy,json,re,subprocess
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration');S=R/'sampling_response_branch'
sys.path.insert(0,str(R))
from review_lit_gray_adaptation import sha,load
def main():
    build=Path((R/'sampling_runtime_probe_build_latest.txt').read_text().strip());status=load(build/'build_status.json')
    assert status['status']=='compiled_plugin_pending_runtime_validation',status
    binary=build/'Plugins/SamplingRuntimeProbe/Binaries/Linux/libUnrealEditor-SamplingRuntimeProbe.so'
    plugin=build/'Plugins/SamplingRuntimeProbe/SamplingRuntimeProbe.uplugin'
    assert sha(binary)==status['binary_sha256']
    protocol=R/'SAMPLING_DRAW_RESPONSE_PROTOCOL_20261030.md'
    cameras=S/'response_camera_prescreen_20261029/visibility_review_and_camera_freeze.json'
    assert load(cameras)['selected_ids']==['0491','3146','1272']
    checkpoint=R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt'
    assert sha(checkpoint)=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
    templatefile=B/'coarse_delta_control/20261029_104944_120544_UTC/plan.json';template=load(templatefile)
    anchor=Path(next(j['texture_replay']['png'] for j in template['jobs'] if j['variant']=='anchor'))
    assert sha(anchor)=='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'
    originaldriver=B/'ue_linux_lit_attack_capture_fsddc.py';originalrunner=B/'run_lit_attack_replay_fsddc.py'
    editor=S/'ue_draw_probe_editor.py';driver=S/'draw_capture_core.py';runner=S/'run_draw_capture.py'
    text=originaldriver.read_text();old="script = BASE / 'attack_inputs/replay_lit_attack_editor.py'"
    assert text.count(old)==1
    text=text.replace(old,"script = Path("+repr(str(editor))+")")
    old="'-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities,MovieRenderPipeline',"
    assert text.count(old)==1
    text=text.replace(old,"'-PLUGIN="+str(plugin)+"', '-EnablePlugins=SamplingRuntimeProbe,PythonScriptPlugin,EditorScriptingUtilities,MovieRenderPipeline',")
    if driver.exists():assert driver.read_text()==text,'Preserve different existing driver'
    else:driver.write_text(text)
    text=originalrunner.read_text();old='import ue_linux_lit_attack_capture_fsddc as core';assert text.count(old)==1
    text=text.replace(old,'import draw_capture_core as core')
    if runner.exists():assert runner.read_text()==text,'Preserve different existing runner'
    else:runner.write_text(text)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out=S/'draw_diagnostics'/stamp;out.mkdir(parents=True,exist_ok=False)
    derivation={'original_driver':str(originaldriver),'original_driver_sha256':sha(originaldriver),'original_runner_sha256':sha(originalrunner),
        'changes':['Only editor script path and read-only plugin arguments changed in core','Only imported core module name changed in runner'],
        'editor_wrapper_sha256':sha(editor),'derived_driver_sha256':sha(driver),'derived_runner_sha256':sha(runner),'plugin_binary_sha256':sha(binary),
        'render_quality_changes':0,'new_frame_budget_stage_D':3,'new_frame_budget_stage_F':16,'total_budget':19}
    (out/'derivation.json').write_text(json.dumps(derivation,indent=2))
    bound={**template['bound_dependencies']}
    for p in [protocol,cameras,checkpoint,templatefile,originaldriver,originalrunner,editor,driver,runner,binary,plugin,build/'creation.json',build/'build_status.json',S/'create_draw_probe_plugin.py',S/'create_runtime_probe_plugin_v2.py',Path(__file__),out/'derivation.json']:
        bound[str(p)]=sha(p)
    protected=dict(template['protected_asset_sha256']);jobs=[];derivations=[]
    for sid in ['4386','0007','1532']:
        source=B/'collection_inputs'/('queue_'+sid+'.utxt')
        if not source.exists() and (B/'probe_inputs'/('queue_'+sid+'.utxt')).exists():
            source=B/'probe_inputs'/('queue_'+sid+'.utxt')
        if source.exists():manifest=source
        else:
            source=B/'collection_inputs/queue_2632.utxt';changes=[]
            def replace(value,path=''):
                if isinstance(value,dict):return {k:replace(v,path+'/'+k) for k,v in value.items()}
                if isinstance(value,list):return [replace(v,path+'/'+str(i)) for i,v in enumerate(value)]
                if not isinstance(value,str):return value
                new=value
                if value=='TACO_LitGray_2632':new='TACO_LitGray_'+sid
                elif value.endswith('/LS_Gray_2632.LS_Gray_2632'):new=value.replace('/LS_Gray_2632.LS_Gray_2632','/LS_Gray_'+sid+'.LS_Gray_'+sid)
                elif value.endswith('\\2632') and 'TACOLitGrayNative' in value:new=value[:-4]+sid
                if new!=value:changes.append({'path':path,'old':value,'new':new})
                return new
            data=replace(load(source));assert len(changes)==3
            # Keep manifests under BASE so unchanged driver's relative resolver works.
            mf=B/('sampling_draw_inputs_'+stamp);mf.mkdir(exist_ok=True)
            manifest=mf/('queue_'+sid+'.utxt');manifest.write_text(json.dumps(data,indent=2))
            derivations.append({'sample_id':sid,'source':str(source),'source_sha256':sha(source),'changes':changes,'manifest':str(manifest),'sha256':sha(manifest)})
        bound[str(source)]=sha(source);bound[str(manifest)]=sha(manifest)
        m=re.search(r'Object:(/Game/TACOReplay/[^"\s]+/LS_Gray_'+sid+r'\.LS_Gray_'+sid+r')',manifest.read_text());assert m,sid
        sequence=m.group(1);package=sequence.rsplit('/',1)[0]
        materials={str(k):package+f'/MI_Neutral_{k}.MI_Neutral_{k}' for k in [0,3]}
        for asset in [sequence,*materials.values()]:
            disk=Path(template['project']).parent/'Content'/Path(asset.split('.',1)[0].removeprefix('/Game/')).with_suffix('.uasset')
            protected[str(disk)]=sha(disk)
        j=copy.deepcopy(template['jobs'][0]);label=sid+'_anchor_draw_probe'
        j.update(label=label,sample_id=sid,variant='anchor_draw_probe',manifest='../'+manifest.parent.name+'/'+manifest.name,manifest_sha256=sha(manifest))
        j['texture_replay'].update(png=str(anchor),png_sha256=sha(anchor),materials=materials,transient_namespace='/Game/TACOReplay/LitAttackTransient_SamplingDraw_'+stamp+'_'+sid)
        j['observation']={'original_replay_sha256':sha(B/'attack_inputs/replay_lit_attack_editor.py'),'per_fragment_mip_usage_measured':False}
        jobs.append(j)
    (out/'manifest_derivations.json').write_text(json.dumps(derivations,indent=2));bound[str(out/'manifest_derivations.json')]=sha(out/'manifest_derivations.json')
    bound.update(protected);assert all(sha(f)==h for f,h in bound.items())
    plan={**template,'jobs':jobs,'driver_sha256':sha(driver),'editor_sha256':sha(editor),'protected_asset_sha256':protected,'bound_dependencies':bound,
        'purpose':'Stage D: three actual anchor MRQ draws with read-only resource and view metadata; no correction or response acceptance',
        'response_protocol_file':str(protocol),'response_protocol_sha256':sha(protocol),'new_final_holdout_images_read':0,'created_utc':datetime.now(timezone.utc).isoformat()}
    plan.pop('comparison_reference',None);(out/'plan.json').write_text(json.dumps(plan,indent=2))
    (R/'sampling_draw_diagnostics_latest.txt').write_text(str(out));print(json.dumps({'folder':str(out),'frames':3,'launched':False}))
    if '--launch' in sys.argv:
        with (out/'supervisor.log').open('x') as f:
            p=subprocess.Popen([sys.executable,'-u',str(runner),'--plan-dir',str(out)],cwd=S,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        (out/'launch_supervisor.json').write_text(json.dumps({'pid':p.pid,'detached':True,'plan_sha256':sha(out/'plan.json')}));print('supervisor_pid',p.pid)
if __name__=='__main__':main()
