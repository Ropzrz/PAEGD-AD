"""Independently rank each model's checkpoints using one shared development rule."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def save(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,indent=2)); tmp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('comparison',type=Path);args=p.parse_args()
    root, base = args.root.resolve(), args.comparison.resolve()
    stage = root / 'experiments/full_texture_multiposition'
    contract = read(base/'attacks/contract.json'); execution=read(contract['execution'])
    assert sha(contract['execution']) == contract['execution_sha256']
    assert sha(contract['schedule']) == contract['schedule_sha256']
    assert read(base/'attacks/worker.json')['status']=='both_attacks_complete'
    ids = execution['development_ids']; assert len(ids)==len(set(ids))==8
    assert not set(ids) & (set(execution['training_rows']) | set(execution['heldout_ids']))
    models=contract['models']; assert set(models)=={'a78','retrained'}
    checkpoints={}
    for name in models:
        assert sha(models[name]['path'])==models[name]['sha256']
        for step in (1000,2000,3000,4000):
            path=base/'attacks'/name/f'checkpoint_{step:04}.json'; c=read(path)
            assert c['step']==step and c['route']=='A' and c['execution_sha256']==contract['execution_sha256']
            for key in ('png','state','codec_entry'): assert sha(c[key])==c[key+'_sha256']
            checkpoints[name,step]=(c,sha(path))
    previous=root/'experiments/prn_ue_loop_20261103/selected_texture_freeze.json'; old=read(previous)
    baseline_entries={'BF':old['original_bf_codec_entry'],'I':old['initial_codec_entry']}
    spec={'models':models,'development_ids':ids,'execution_sha256':sha(contract['execution']),
          'rank_rule':'per model PRN-only, BF eligible: most vehicle clears, then region clears, then corresponding net gains, retained clears, earliest step',
          'checkpoints':{f'{n}_{s}':h for (n,s),(c,h) in checkpoints.items()},
          'baseline_entries':{k:{'path':v,'sha256':sha(v)} for k,v in baseline_entries.items()},
          'code_sha256':sha(Path(__file__)),'final_holdout_detector_results_read':0}
    out=base/'development_model_comparison';out.mkdir(exist_ok=True)
    if (out/'selection_protocol.json').exists(): assert read(out/'selection_protocol.json')==spec
    else:
        with (out/'selection_protocol.json').open('x') as f: json.dump(spec,f,indent=2)
    sys.path[:0]=[str(stage/'code'),str(root/'experiments/ue_surface_gradient_20261105/code'),
                  str(root/'experiments/prn_ue_loop_20261103/code'),str(root/'code')]
    from native_launch_lock import admitted_native_launch
    from run_aux_capture import BASE
    selector=stage/'execution_main/launch_logs/long_gpu54_admission_probe.py'
    def idle(folder):
        while True:
            path=folder/f'admission_{time.time_ns()}.json'
            try:
                run=subprocess.run(['python3',str(selector),'--min-free-mib','20000','--stable-seconds','60',
                                    '--exclude-gpus','0,1','--output',str(path)],timeout=420)
                if run.returncode==0 and path.exists():
                    g=read(path)
                    if g.get('chosen') and g['chosen']['physical_index']==2 and not g['chosen']['foreign_pids_at_admission']: return g
            except subprocess.TimeoutExpired: pass
            time.sleep(30)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            save(out/'worker.json',{'status':'waiting_for_GPU2','pid':os.getpid()})
            with admitted_native_launch(out,BASE/'guarded_collection.lock',idle) as gpu:
                os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid']
                evaluate(root, out, spec, checkpoints, baseline_entries, models, gpu)
            save(out/'worker.json',{'status':'development_selection_complete','pid':os.getpid(),'selection_sha256':sha(out/'selection.json')})
        except BaseException as exc:
            save(out/'worker.json',{'status':'stopped_inspect','pid':os.getpid(),'error':repr(exc)})
            raise

def evaluate(root,out,spec,checkpoints,baseline_entries,models,gpu):
    import numpy as np
    from PIL import Image
    import torch
    from surface_prior import SurfacePrior
    from surface_metrics import evaluator
    from runtime_inputs import mip_chain
    from prn_texture_preserve import load_checkpoint
    from select_development_texture import outcomes,rank
    torch.cuda.set_device(0);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    detector=evaluator();ids=spec['development_ids'];choices={}
    for name,model in models.items():
        prior=SurfacePrior(ids)
        if name=='retrained':
            prior.model=load_checkpoint(model['path'],'cuda:0').eval().requires_grad_(False)
            prior.before={k:v.detach().cpu().clone() for k,v in prior.model.state_dict().items()}
            prior.bindings[str(model['path'])]=model['sha256']
        groups={k:(read(v),None) for k,v in baseline_entries.items()}
        groups.update({str(step):(read(c['codec_entry']),c) for (n,step),(c,_) in checkpoints.items() if n==name})
        measured={}
        for group,(entry,checkpoint) in groups.items():
            folder=out/name/group;folder.mkdir(parents=True,exist_ok=True)
            mips={level:t.cuda() for level,t in mip_chain(entry,prior.levels.values()).items()}
            rows={}
            for sid in ids:
                receipt=folder/f'{sid}.json'; png=folder/f'{sid}.png'
                if receipt.exists():
                    row=read(receipt); assert row['texture_sha256']==entry['png_sha256'] and sha(png)==row['png_sha256']
                else:
                    with torch.inference_mode():
                        image=prior.scene(sid,mips[prior.levels[sid]])
                        pixels=image[0].detach().clamp(0,1).mul(255).round().byte().cpu().permute(1,2,0).numpy()
                    temp=png.with_suffix('.tmp');Image.fromarray(np.asarray(pixels)).save(temp,format='PNG');temp.replace(png)
                    row=detector.measure(png,sid);row.update(view_id=sid,texture_sha256=entry['png_sha256'],official_detections=row['detections']);save(receipt,row)
                    del image,pixels
                rows[sid]=row
            measured[group]=rows;del mips
            save(out/'worker.json',{'status':'scoring_development','pid':os.getpid(),'model':name,'group':group,'gpu':gpu['chosen']})
        baseline={x:{'PRN':measured[x]} for x in ('BF','I')};candidates=[]
        for step in (1000,2000,3000,4000):
            results=outcomes(ids,baseline,{'PRN':measured[str(step)]},('PRN',))
            c,_=checkpoints[name,step]
            candidates.append({'step':step,'png':c['png'],'png_sha256':c['png_sha256'],'outcomes':results,'rank':rank(results,step,name)})
        selected=min(candidates,key=lambda x:x['rank'])
        choices[name]={'selected':selected,'candidates':candidates,'model_sha256':model['sha256']}
        prior.unchanged()
        del prior
    save(out/'selection.json',{'status':'both_selected','protocol_sha256':sha(out/'selection_protocol.json'),
                               'development_ids':ids,'choices':choices,'final_holdout_detector_results_read':0})

if __name__=='__main__':main()
