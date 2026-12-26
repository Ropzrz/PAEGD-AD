"""Separate waiter; never changes sources bound by the running capture/evaluator."""
import sys,os,json,time,subprocess
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def ident(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[19]
    except FileNotFoundError:return None
def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def main():
    f=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip());native=f/'native';statefile=native/'packaging_chain_status.json'
    if '--worker' not in sys.argv:
        parent=load(native/'post_native_chain_status.json')['pid'];start=ident(parent);assert start is not None and not (native/'packaging_binding.json').exists()
        save(native/'packaging_binding.json',{'parent_pid':parent,'parent_start_ticks':start,'sources':{str(p):sha(p) for p in [Path(__file__),S/'package_supplement_runtime.py',S/'package_supplement_visuals.py']}})
        with (native/'packaging_supervisor.log').open('x') as log:
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1')
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker'],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'pid':p.pid,'parent_pid':parent,'parent_start_ticks':start,'detached':True}));return
    b=load(native/'packaging_binding.json');state={'status':'waiting_for_bound_cpu_evaluation','pid':os.getpid(),'parent_pid':b['parent_pid'],'gpu_used':False,'attack_autostart_permitted':False};save(statefile,state)
    try:
        while ident(b['parent_pid'])==b['parent_start_ticks']:time.sleep(20)
        parent=load(native/'post_native_chain_status.json');assert parent['status']=='completed_response_measurements_pending_actual_visual_and_provenance',parent
        assert all(sha(p)==h for p,h in b['sources'].items())
        state['status']='packaging_runtime_and_visuals';save(statefile,state)
        for name in ['package_supplement_runtime.py','package_supplement_visuals.py']:
            code=subprocess.run([sys.executable,'-u',str(S/name)],cwd=R).returncode;assert code==0,(name,code)
        state.update(status='completed_packaging_pending_actual_manual_visual_review',index_sha256=sha(native/'visual_review_package/index.json'));save(statefile,state)
    except Exception as e:
        state.update(status='failed_packaging_chain_preserve_no_retry',error=repr(e));save(statefile,state);raise
if __name__=='__main__':main()
