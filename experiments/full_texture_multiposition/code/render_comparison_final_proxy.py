"""Render BF/I/selected F per model and UE repeat using each measured mip."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from native_launch_lock import admitted_native_launch

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('comparison',type=Path);a=ap.parse_args()
    root,base=a.root.resolve(),a.comparison.resolve();stage=root/'experiments/full_texture_multiposition'
    queue_path=base/'final_native/queue.json';q=read(queue_path);queue_sha=sha(queue_path)
    holdout_path=stage/'next_holdout_gray_QA/holdout_reserve24_frozen.json';holdout=read(holdout_path)
    contract=read(base/'attacks/contract.json');selection=read(base/'development_model_comparison/selection.json')
    assert read(base/'final_native/worker.json')['status']=='all_192_pending_visual_QA'
    assert q['holdout_sha256']==sha(holdout_path) and q['selection_sha256']==sha(base/'development_model_comparison/selection.json')
    assert len(holdout['views'])==24 and selection['status']=='both_selected'
    receipts={}
    for item in q['queue']:
        p=Path(item['plan']);assert sha(p)==item['plan_sha256']
        rp=p.parent/'production_receipt.json';r=read(rp)
        assert r['queue_sha256']==queue_sha and r['plan_sha256']==item['plan_sha256']
        assert (r['view_id'],r['condition'],r['repeat'])==(item['view_id'],item['condition'],item['repeat'])
        assert r['texture_sha256']==q['selected_textures'][item['condition']]['png_sha256'] and sha(r['png'])==r['sha256']
        receipts[item['view_id'],item['condition'],item['repeat']]={'path':str(rp),'sha256':sha(rp),'resident_level':r['resident_level']}
    assert len(receipts)==192
    views={}
    for sid,row in holdout['views'].items():
        assert sha(row['context'])==row['context_sha256'] and row['visual_and_numeric_QA_passed']
        c=read(row['context']);assert c['sample_id']==sid and c['numeric_QA_passed']
        assert sha(c['geometry'])==c['geometry_sha256']
        for v in c['inputs'].values(): assert sha(v['path'])==v['sha256']
        views[sid]=c
    old=read(root/'experiments/prn_ue_loop_20261103/selected_texture_freeze.json')
    entries={'BF':old['original_bf_codec_entry'],'I':old['initial_codec_entry'],
             'F_a78':q['selected_textures']['F_a78']['codec_entry'],
             'F_retrained':q['selected_textures']['F_retrained']['codec_entry']}
    for condition,path in entries.items(): assert read(path)['png_sha256']==q['selected_textures'][condition]['png_sha256']
    for model in contract['models'].values(): assert sha(model['path'])==model['sha256']
    out=base/'final_proxy';out.mkdir(exist_ok=True)
    binding={'queue_sha256':queue_sha,'holdout_sha256':sha(holdout_path),'selection_sha256':q['selection_sha256'],
             'contract_sha256':sha(base/'attacks/contract.json'),'code_sha256':sha(Path(__file__)),
             'mip_policy':'each matching native frame measured residency','final_detector_results_read':0}
    if (out/'inputs.json').exists():assert read(out/'inputs.json')==binding
    else:
        with (out/'inputs.json').open('x') as f:json.dump(binding,f,indent=2)
    sys.path[:0]=[str(stage/'code'),str(root/'experiments/ue_surface_gradient_20261105/code'),str(root/'experiments/prn_ue_loop_20261103/code'),str(root/'code')]
    from run_aux_capture import BASE
    selector=stage/'execution_main/launch_logs/long_gpu54_admission_probe.py'
    def idle(folder):
        while True:
            p=folder/f'admission_{time.time_ns()}.json'
            try:
                proc=subprocess.run(['python3',str(selector),'--min-free-mib','20000','--stable-seconds','60','--exclude-gpus','0,1','--output',str(p)],timeout=420)
                if proc.returncode==0 and p.exists():
                    gpu=read(p)
                    if gpu.get('chosen') and gpu['chosen']['physical_index']==2 and not gpu['chosen']['foreign_pids_at_admission']:return gpu
            except subprocess.TimeoutExpired:pass
            time.sleep(30)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            save(out/'worker.json',{'status':'waiting_for_GPU2','pid':os.getpid()})
            with admitted_native_launch(out,BASE/'guarded_collection.lock',idle) as gpu:
                os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid']
                run(out,views,receipts,entries,contract,queue_sha,gpu)
            save(out/'worker.json',{'status':'proxy_complete_pending_visual_QA','pid':os.getpid(),'frames_sha256':sha(out/'proxy_frames.json')})
        except BaseException as exc:
            save(out/'worker.json',{'status':'stopped_inspect','pid':os.getpid(),'error':repr(exc)})
            raise

def run(out,views,receipts,entries,contract,queue_sha,gpu):
    import numpy as np
    from PIL import Image
    import torch
    from a78_prior_execution import A78Prior
    from prn_texture_preserve import load_checkpoint
    from runtime_inputs import mip_chain
    torch.cuda.set_device(0);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    frames=[]
    for model in ('a78','retrained'):
        prior=A78Prior([],device='cuda:0');prior.ids=tuple(views);prior.rows=views;prior.cameras={sid:{'geometry':row['geometry']} for sid,row in views.items()}
        if model=='retrained':
            src=contract['models'][model];prior.model=load_checkpoint(src['path'],'cuda:0').eval().requires_grad_(False)
            prior.before={k:v.detach().cpu().clone() for k,v in prior.model.state_dict().items()};prior.bindings[src['path']]=src['sha256']
        for condition in ('BF','I','F_'+model):
            entry=read(entries[condition]);levels={receipts[sid,condition,rep]['resident_level'] for sid in views for rep in (1,2)}
            mips={k:v.cuda() for k,v in mip_chain(entry,levels).items()}
            for sid in views:
                for rep in (1,2):
                    native=receipts[sid,condition,rep];level=native['resident_level'];folder=out/model/condition/f'r{rep}';folder.mkdir(parents=True,exist_ok=True)
                    png=folder/f'{sid}.png';rp=folder/f'{sid}.json'
                    if rp.exists():
                        row=read(rp);assert row['queue_sha256']==queue_sha and row['native_receipt_sha256']==native['sha256'] and sha(png)==row['image_sha256']
                    else:
                        with torch.inference_mode():
                            image=prior.scene(sid,mips[level]);pixels=image[0].clamp(0,1).mul(255).round().byte().cpu().permute(1,2,0).numpy()
                        tmp=png.with_suffix('.tmp');Image.fromarray(np.asarray(pixels)).save(tmp,format='PNG');tmp.replace(png)
                        row={'model':model,'view_id':sid,'condition':condition,'repeat':rep,'resident_level':level,'native_receipt':native['path'],'native_receipt_sha256':native['sha256'],'texture_sha256':entry['png_sha256'],'image':str(png),'image_sha256':sha(png),'queue_sha256':queue_sha}
                        save(rp,row);del image,pixels
                    frames.append(row)
            del mips
            save(out/'worker.json',{'status':'rendering_proxy','pid':os.getpid(),'model':model,'condition':condition,'completed':len(frames),'total':288,'gpu':gpu['chosen']})
        prior.unchanged();del prior
    assert len(frames)==288
    save(out/'proxy_frames.json',{'queue_sha256':queue_sha,'frames':frames,'final_detector_results_read':0})
if __name__=='__main__':main()
