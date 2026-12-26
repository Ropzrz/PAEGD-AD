"""Detached zeroMRQ production-project metadata probe; never modifies config."""
import os,sys,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration');sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha

def main():
    if '--worker' not in sys.argv:
        o=R/'sampling_response_branch/runtime_metadata'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');o.mkdir(parents=True,exist_ok=False)
        (R/'sampling_runtime_metadata_latest.txt').write_text(str(o))
        with (o/'supervisor.log').open('x') as f:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(o)],cwd=R,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'pid':p.pid,'out':str(o),'detached':True}));return
    o=Path(sys.argv[-1]);planfile=B/'coarse_delta_control/20261029_104944_120544_UTC/plan.json';p=load(planfile)
    assert all(sha(f)==h for f,h in p['protected_asset_sha256'].items())
    before={str(Path(p['project']).parent/'Config/DefaultEngine.ini'):sha(Path(p['project']).parent/'Config/DefaultEngine.ini'),p['project']:sha(p['project'])}
    pre=subprocess.run(['python3',str(B/'select_ue_guarded_gpu.py'),'--min-free-mib','6000','--stable-seconds','20','--exclude-gpus','','--output',str(o/'gpu_preflight.json')],capture_output=True,text=True)
    assert pre.returncode==0,pre.stdout+pre.stderr
    gpu=load(o/'gpu_preflight.json');assert gpu['chosen']['used_mib']<100 and not gpu['chosen']['foreign_pids_at_admission'],'Probe requires idle card'
    build=Path((R/'sampling_runtime_probe_build_latest.txt').read_text().strip());built=load(build/'build_status.json')
    binary=build/'Plugins/SamplingRuntimeProbe/Binaries/Linux/libUnrealEditor-SamplingRuntimeProbe.so';plugin=build/'Plugins/SamplingRuntimeProbe/SamplingRuntimeProbe.uplugin'
    assert built['status']=='compiled_plugin_pending_runtime_validation' and sha(binary)==built['binary_sha256']
    script=Path(__file__).with_name('ue_runtime_material_probe_v3.py');env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);env['TACO_SAMPLING_METADATA_OUT']=str(o)
    command=[str(Path(p['engine'])/'Engine/Binaries/Linux/UnrealEditor-Cmd'),p['project'],'/Engine/Maps/Entry','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],
       '-ddc=InstalledNoZenLocalFallback','-RenderOffscreen','-nohmd','-corelimit=8','-ExecutePythonScript='+str(script),'-ScriptErrorsAreFatal',
       '-PLUGIN='+str(plugin),'-EnablePlugins=SamplingRuntimeProbe,PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout','-FullStdOutLogOutput','-abslog='+str(o/'engine.log')]
    state={'status':'running_zero_mrq_metadata_probe','pid':os.getpid(),'physical_gpu':gpu['chosen']['physical_index'],'sources':{str(f):sha(f) for f in [Path(__file__),script]},'protected_project_config_sha256':before,'new_mrq_frames':0}
    state['plugin_sources']={str(f):sha(f) for f in [binary,plugin,build/'creation.json',build/'build_status.json']}
    with (o/'stdout.log').open('x') as f:
        child=subprocess.Popen(command,cwd=Path(p['project']).parent,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);state['child_pid']=child.pid
        (o/'status.json').write_text(json.dumps(state,indent=2));code=child.wait()
    assert all(sha(f)==h for f,h in before.items()) and all(sha(f)==h for f,h in p['protected_asset_sha256'].items())
    complete=(o/'metadata.json').exists() and load(o/'metadata.json')['status']=='completed_runtime_metadata_with_explicit_missing_fields'
    state.update(status='completed_zero_mrq_metadata_probe' if code==0 and complete else 'failed_zero_mrq_probe_preserve_no_retry',exit_code=code)
    (o/'status.json').write_text(json.dumps(state,indent=2));print(state['status'])

if __name__=='__main__':main()
