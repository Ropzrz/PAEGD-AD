"""Detached GPU1 actual-codec/proxy stage; no native response auto-admission."""
import os,sys,json,subprocess,time
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def main():
    if '--worker' not in sys.argv:
        folder=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip())
        assert load(folder/'generation_status.json')['status']=='completed_three_supplemental_finite_pairs_pending_codec'
        assert not (folder/'codec_proxy_status.json').exists()
        with (folder/'codec_proxy_supervisor.log').open('x') as f:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(folder)],cwd=R,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'pid':p.pid,'folder':str(folder),'detached':True}));return
    folder=Path(sys.argv[-1]);session=folder/'codec_session';session.mkdir(exist_ok=False)
    for name in ['requests','responses','payloads','client_pngs']:(session/name).mkdir()
    state={'status':'waiting_for_authorized_capacity_stage2','pid':os.getpid(),'folder':str(folder),'sources':{str(p):sha(p) for p in [Path(__file__),S/'predict_supplement_stage2.py',R/'ue_codec_online_editor.py',R/'ue_codec_client.py']}}
    save(folder/'codec_proxy_status.json',state);engine=None
    try:
        while True:
            check=subprocess.run(['python3',str(B/'select_ue_guarded_gpu.py'),'--min-free-mib','15500','--stable-seconds','20','--exclude-gpus','','--output',str(session/'gpu_preflight.json')],capture_output=True,text=True)
            if check.returncode==0:
                gpu=load(session/'gpu_preflight.json')
                if gpu['chosen']['free_mib']>=15500:break
            time.sleep(30)
        assert gpu['chosen']['physical_index'] in [0,1,2,3]
        save(session/'session.json',{'max_requests':7,'generation_status_sha256':sha(folder/'generation_status.json'),'method_manifest_sha256':sha(folder/'method_manifest.json'),'source_sha256':state['sources']})
        project=B/'codec_bridge/20261028_160425_UTC'
        env=os.environ.copy();env.update(gpu['launch_environment']);env.pop('CUDA_VISIBLE_DEVICES',None);env['TACO_CODEC_ONLINE_SESSION']=str(session)
        command=[str(B/'UE_5.5.4_e20acd77e6ca/Engine/Binaries/Linux/UnrealEditor-Cmd'),str(project/'CodecProbe.uproject'),'/Engine/Maps/Entry','-ddc=InstalledNoZenLocalFallback','-editor','-vulkan',gpu['ue_graphicsadapter_argument'],'-RenderOffscreen','-nohmd','-corelimit=8',
            '-ExecutePythonScript='+str(R/'ue_codec_online_editor.py'),'-ScriptErrorsAreFatal','-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities','-unattended','-nosplash','-nosound','-stdout','-FullStdOutLogOutput','-abslog='+str(session/'engine.log')]
        save(session/'launch.json',{'command':command,'project_sha256':sha(project/'CodecProbe.uproject'),'gpu':gpu['chosen']})
        with (session/'stdout.log').open('x') as f,(session/'proxy.log').open('x') as g:
            engine=subprocess.Popen(command,cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            client=subprocess.Popen([sys.executable,'-u',str(S/'predict_supplement_stage2.py'),str(folder)],cwd=R,stdin=subprocess.DEVNULL,stdout=g,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(status='running_actual7_codec_and_frozen18_independent_proxy',engine_pid=engine.pid,client_pid=client.pid,physical_gpu=gpu['chosen']['physical_index']);save(folder/'codec_proxy_status.json',state)
            code=client.wait()
            if code!=0:raise RuntimeError('Proxy failed; preserve no retry: '+str(code))
            enginecode=engine.wait(timeout=900);assert enginecode==0 and load(session/'worker_completed.json')['requests']==7
        report=load(folder/'predictions.json');assert report['status'] in ['completed_frozen_finite_proxy_predictions','rejected_independent_proxy_finite_direction']
        state.update(status='completed_stage2_proxy_ready_for_merged_contract_not_native' if report['all_proxy_finite_directions_passed'] else 'rejected_stage2_stop_no_native_or_attack',predictions_sha256=sha(folder/'predictions.json'))
        assert all(sha(f)==h for f,h in state['sources'].items());save(folder/'codec_proxy_status.json',state)
    except Exception as e:
        state.update(status='failed_codec_proxy_preserve_no_retry',error=repr(e));save(folder/'codec_proxy_status.json',state);raise
    finally:
        if engine is not None and engine.poll() is None:engine.terminate()
if __name__=='__main__':main()
