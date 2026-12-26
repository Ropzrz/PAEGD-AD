"""Bind one live native PID, then run same-CPU response evaluation independently."""
import os,sys,json,subprocess,time
from pathlib import Path
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def ident(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[19]
    except FileNotFoundError:return None
def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def main():
    if '--worker' not in sys.argv:
        f=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip());native=f/'native';pid=load(native/'launch_supervisor.json')['pid'];start=ident(pid)
        assert start is not None and not (native/'post_native_binding.json').exists()
        sources={str(p):sha(p) for p in [Path(__file__),S/'evaluate_supplement_response.py',S/'supplement_response_metrics.py',f/'combined_predictions.json',native/'plan.json']}
        save(native/'post_native_binding.json',{'native_pid':pid,'native_start_ticks':start,'sources':sources})
        with (native/'post_native_supervisor.log').open('x') as log:
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONPATH=str(R/'tools/editable_response_cpu_20261029'))
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(f)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'post_native_pid':p.pid,'native_pid':pid,'native_start_ticks':start,'detached':True}));return
    f=Path(sys.argv[-1]);native=f/'native';binding=load(native/'post_native_binding.json');statusfile=native/'post_native_chain_status.json'
    state={'status':'waiting_for_bound16_native','pid':os.getpid(),'native_pid':binding['native_pid'],'native_start_ticks':binding['native_start_ticks'],'gpu_used':False,'attack_autostart_permitted':False};save(statusfile,state)
    try:
        while ident(binding['native_pid'])==binding['native_start_ticks']:time.sleep(20)
        ns=load(native/'status.json');assert ns['status']=='completed_awaiting_quality_and_memory_review' and len(ns['results'])==16,ns
        assert all(sha(p)==h for p,h in binding['sources'].items())
        command=[sys.executable,'-u',str(S/'evaluate_supplement_response.py'),'--plan-dir',str(native),'--predictions',str(f/'combined_predictions.json')]
        with (native/'cpu_response.log').open('x') as log:
            child=subprocess.Popen(command,cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(status='running_same_cpu40_scene128_response_evaluation',child_pid=child.pid);save(statusfile,state);code=child.wait()
        assert code==0,('CPU evaluation failed; preserve no retry',code)
        report=native/'finite_response_evaluation/review.json';r=load(report)
        assert r['status']=='completed_finite_response_measurements_pending_actual_visual_and_provenance'
        state.update(status='completed_response_measurements_pending_actual_visual_and_provenance',review_sha256=sha(report),all_six_independent_numeric_checks_passed=r['all_six_independent_numeric_checks_passed'])
        save(statusfile,state)
    except Exception as e:
        state.update(status='failed_post_native_chain_preserve_no_retry',error=repr(e));save(statusfile,state);raise
if __name__=='__main__':main()
