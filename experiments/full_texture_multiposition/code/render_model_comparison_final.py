"""Render the frozen UE model-comparison queue on physical GPU2."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from native_launch_lock import admitted_native_launch
from render_gray_witnesses import inspect
from render_moved_gray_batch import COMPLETE, WAITING, prior_status, is_no_output_oom

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('queue',type=Path);a=ap.parse_args()
    root,qp=a.root.resolve(),a.queue.resolve();out=qp.parent;q=read(qp);digest=sha(qp)
    assert q['kind']=='model_comparison_final' and q['planned_native_frames']==len(q['queue'])==192
    views={r['view_id'] for r in q['queue']};conditions={'BF','I','F_a78','F_retrained'}
    assert len(views)==24 and {(r['view_id'],r['condition'],r['repeat']) for r in q['queue']}=={(v,c,n) for v in views for c in conditions for n in (1,2)}
    for texture in q['selected_textures'].values():assert sha(texture['png'])==texture['png_sha256']
    sys.path[:0]=[str(root/'experiments/ue_surface_gradient_20261105/code'),str(root/'experiments/prn_ue_loop_20261103/code/native_adapter')]
    from draw_capture_core import render
    from run_aux_capture import BASE
    selector=root/'experiments/full_texture_multiposition/execution_main/launch_logs/long_gpu54_admission_probe.py'
    def idle(folder):
        while True:
            path=folder/f'admission_{time.time_ns()}.json'
            try:
                proc=subprocess.run(['python3',str(selector),'--min-free-mib','20000','--stable-seconds','60','--exclude-gpus','0,1','--output',str(path)],timeout=420)
                if proc.returncode==0 and path.exists():
                    gpu=read(path)
                    if gpu.get('chosen') and gpu['chosen']['physical_index']==2 and not gpu['chosen']['foreign_pids_at_admission']:return gpu
            except subprocess.TimeoutExpired:pass
            time.sleep(30)
    def attempt(folder,plan):
        state=prior_status(folder)
        if state!=COMPLETE:
            if state not in (None,WAITING):
                if is_no_output_oom(folder,plan):return None
                raise RuntimeError(f'Prior attempt requires inspection: {folder}: {state}')
            try:
                with admitted_native_launch(folder,BASE/'guarded_collection.lock',idle) as gpu:
                    if state==WAITING:(folder/'status.json').rename(folder/'waiting_status.json')
                    render(folder,preflight_callback=lambda *_:gpu)
            except Exception:
                if is_no_output_oom(folder,plan):return None
                raise
        return inspect(folder,plan,sha)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for i,item in enumerate(q['queue']):
                path=Path(item['plan']);folder=path.parent;assert folder.parent==out and sha(path)==item['plan_sha256']
                plan=read(path);job,=plan['jobs'];assert job['sample_id']==item['view_id'] and job['variant']==item['condition']
                assert plan['stage_request']['repeat']==item['repeat']
                assert job['texture_replay']['png_sha256']==q['selected_textures'][item['condition']]['png_sha256']
                receipt=folder/'production_receipt.json'
                if receipt.exists():
                    row=read(receipt);assert row['queue_sha256']==digest and row['plan_sha256']==sha(path) and sha(row['png'])==row['sha256'];continue
                save(out/'worker.json',{'status':'waiting_or_rendering','index':i,'total':192,'active':folder.name,'pid':os.getpid(),'queue_sha256':digest})
                row=attempt(folder,plan)
                if row is None:
                    recovery=folder/'recovery01';recovery.mkdir(exist_ok=True);rp=recovery/'plan.json'
                    if not rp.exists():shutil.copyfile(path,rp)
                    assert sha(rp)==sha(path);row=attempt(recovery,plan)
                if row is None:raise RuntimeError(f'No-output OOM after fixed recovery: {folder}')
                row.update(queue_sha256=digest,plan_sha256=sha(path),texture_sha256=job['texture_replay']['png_sha256'],condition=item['condition'],repeat=item['repeat'])
                save(receipt,row)
            save(out/'worker.json',{'status':'all_192_pending_visual_QA','total':192,'pid':os.getpid(),'queue_sha256':digest})
        except BaseException as exc:
            save(out/'worker.json',{'status':'stopped_inspect','pid':os.getpid(),'error':repr(exc),'queue_sha256':digest})
            raise
if __name__=='__main__':main()
