"""Independent3epoch structural experiment from the completed lit-gray RGB PRN."""
import argparse
import copy
import json
from pathlib import Path
import random
import time

import torch

import adapt_prn_lit_gray as shared
from adapt_prn_regions import prepare_view, edge_mae, response_preflight
from audit_prn import sha256, write_json
from editable_regions import masked_mae
from lit_gray_dataset import LitGrayDataset
from prn_texture_preserve import ARCHITECTURE, load_checkpoint

SOURCE_SHA = '5f0a178147422c2a78495e0810ef59b5043a38b57bcd2680830f2974814d7396'


def provenance(plan, path):
    return {**shared.config(plan, path), 'architecture': ARCHITECTURE,
            'frequency_kernel': 5, 'base_rgb_checkpoint_sha256': SOURCE_SHA}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['plan','smoke','train'], required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--source-rgb-run', type=Path, default=Path('prn_lit_gray_adapt/run_20261028_052647_UTC'))
    args = parser.parse_args(); root = args.run_dir
    source = args.source_rgb_run.resolve(); old = json.loads((source/'summary.json').read_text())
    source_plan = json.loads((source/'plan.json').read_text())
    if old['status'] != 'completed' or old['best_sha256'] != SOURCE_SHA or sha256(source/'best.pt') != SOURCE_SHA:
        raise ValueError('Completed exact3epoch RGB source checkpoint required')
    if old['texture_response']['gradient']['status'] != 'passed': raise ValueError('Source derivative failed')
    dataset = LitGrayDataset('MovieRenders', 'images', gray_manifest=source_plan['gray_manifest'], source_plan=source_plan['source_plan'])
    if sha256(Path(source_plan['gray_manifest'])) != shared.MANIFEST_SHA: raise ValueError('Accepted gray inputs changed')
    plan = copy.deepcopy(source_plan)
    files = list(shared.SOURCES)+['prn_texture_preserve.py','adapt_prn_texture_preserve.py']
    plan.update(architecture=ARCHITECTURE, checkpoint=str(source/'best.pt'), checkpoint_sha256=SOURCE_SHA,
        source_rgb_run=str(source), source_rgb_plan_sha256=sha256(source/'plan.json'),
        source_rgb_summary_sha256=sha256(source/'summary.json'),
        source_sha256={f:sha256(Path(__file__).with_name(f)) for f in files},
        training={'epochs':3,'lr':1e-5,'accumulation':8,'edge_weight':.25,'precision':'FP32',
                  'saved_tensors':'CPU','batchnorm_dropout':'eval; trainable weights','seed':2026},
        structure={'frequency_kernel':5,'texture_bypass':'locally color-scaled raw high-pass',
                   'lighting_detail_bypass':'locally color-scaled actual lit-gray high-pass',
                   'trainable':'all source PRN weights plus two per-channel bypass strengths',
                   'limitations':'Local frequency approximation, not a physical material/light simulator. Reference context still fixed outside editable region.'},
        selection='Minimum validation MAE + .25*edge MAE among initial structural model and3 epochs; no monitored fitting')
    for role, ids in plan['sample_ids'].items():
        if [dataset.samples[i]['sample_id'] for i in plan['indices'][role]] != ids: raise ValueError('Frozen roles changed')
    if sha256(Path('Truck/Truck.obj')) != plan['obj_sha256'] or sha256(Path('material_alignment/verified_mapping.json')) != plan['mapping_sha256']:
        raise ValueError('Verified geometry/material identity changed')
    path = root/'plan.json'
    if path.exists():
        if json.loads(path.read_text()) != plan: raise ValueError('Frozen structural experiment changed')
    else:
        root.mkdir(parents=True,exist_ok=False);write_json(path,plan)
    if args.phase=='plan': print(str(path),flush=True);return
    torch.manual_seed(2026);device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from renderer import DifferentiableRenderer
    first=dataset[plan['indices']['train'][0]]
    renderer=DifferentiableRenderer('Truck/Truck.obj',device=device,image_size=first['x_ref'].shape[-2:],
                ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping='material_alignment/verified_mapping.json').to(device).eval()
    renderer.requires_grad_(False);model=load_checkpoint(source/'best.pt',device,initialize_from_rgb=True)
    cfg=provenance(plan,path)
    if args.phase=='smoke':
        # Reuse the actual forward/backward/Adam/exact-save test, recording this architecture.
        old_config=shared.config;shared.config=lambda p,f:{**old_config(p,f),'architecture':ARCHITECTURE,'frequency_kernel':5,'base_rgb_checkpoint_sha256':SOURCE_SHA}
        args.lr=1e-5;args.edge_weight=.25
        shared.smoke(args,model,renderer,dataset,plan,device)
        return
    gate=json.loads((root/'smoke.json').read_text())
    if gate['status']!='passed' or gate['plan_sha256']!=sha256(path):raise ValueError('Matching structural smoke required')
    if (root/'summary.json').exists():raise FileExistsError('Structural adaptation already attempted')
    ids=plan['sample_ids']['validation'][:8]+plan['sample_ids']['monitored']
    initial={role:shared.evaluate(model,renderer,dataset,plan['indices'][role],device,root,'initial_'+role,ids)
             for role in ['validation','monitored']}
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-5)
    def score(metrics):return metrics['mean_editable_mae']+.25*metrics['mean_editable_edge_mae']
    best=score(initial['validation']);best_epoch=0
    shared.save_state(root/'best.pt',model,optimizer,0,best,cfg)
    summary={'status':'running','plan_sha256':sha256(path),'architecture':ARCHITECTURE,
             'initial':initial,'source_rgb':{role:old['best_'+role] for role in ['validation','monitored']},'epochs':[]}
    write_json(root/'summary.json',summary)
    for epoch in range(1,4):
        order=list(plan['indices']['train']);random.Random(2026+epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True);losses=[];started=time.time()
        for n,index in enumerate(order):
            sample=dataset[index];_,inputs,ref,mask,_,_=prepare_view(renderer,sample,device)
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                pred=model(inputs,sample['x_gray'][None].to(device),sample['x_d'][None].to(device))
                loss=masked_mae(pred,ref,mask)+.25*edge_mae(pred,ref,mask)
            if not torch.isfinite(loss):raise ValueError('Nonfinite structural loss')
            size=min(8,len(order)-(n//8)*8);(loss/size).backward();losses.append(float(loss.detach()))
            if (n+1)%8==0 or n+1==len(order):
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite structural gradient')
                optimizer.step();optimizer.zero_grad(set_to_none=True)
            del pred,loss,inputs,ref,mask
            if n%8==0:shared.progress(root,phase='training',epoch=epoch,complete=n+1,expected=len(order),loss=losses[-1])
        val=shared.evaluate(model,renderer,dataset,plan['indices']['validation'],device,root,f'epoch{epoch}_validation')
        if score(val)<best:
            best=score(val);best_epoch=epoch;shared.save_state(root/'best.pt',model,optimizer,epoch,best,cfg)
        shared.save_state(root/'latest.pt',model,optimizer,epoch,best,cfg)
        summary['epochs'].append({'epoch':epoch,'train_loss':sum(losses)/len(losses),'validation':val,'seconds':time.time()-started})
        summary.update(best_epoch=best_epoch,best_validation_joint_score=best);write_json(root/'summary.json',summary)
    model=load_checkpoint(root/'best.pt',device)
    for role in ['validation','monitored']:
        summary['best_'+role]=shared.evaluate(model,renderer,dataset,plan['indices'][role],device,root,'best_'+role,ids)
    model.requires_grad_(False)
    summary['texture_response']=response_preflight(model,renderer,dataset[plan['indices']['monitored'][0]],device,True)
    summary.update(status='completed',best_epoch=best_epoch,best_sha256=sha256(root/'best.pt'),attack_transfer_validated=False)
    write_json(root/'summary.json',summary);shared.progress(root,phase='structural_adaptation_and_evaluation_completed',best_epoch=best_epoch)


if __name__=='__main__':main()
