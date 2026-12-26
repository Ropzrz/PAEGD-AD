"""Train-only bounded regression of six frequency-bypass coefficients.

The completed RGB base stays frozen. No validation/monitored target is used
to estimate coefficients. Every candidate is evaluated honestly afterwards.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import adapt_prn_lit_gray as shared
from adapt_prn_regions import prepare_view, response_preflight
from audit_prn import sha256, write_json
from lit_gray_dataset import LitGrayDataset
from prn_texture_preserve import ARCHITECTURE, load_checkpoint

SOURCE_SHA='5f0a178147422c2a78495e0810ef59b5043a38b57bcd2680830f2974814d7396'


def bounded_two_variable(a,b):
    candidates=[]
    unconstrained=np.linalg.lstsq(a,b,rcond=1e-12)[0]
    if np.all(unconstrained>=0) and np.all(unconstrained<=2):candidates.append(unconstrained)
    for value in [0.,2.]:
        candidates.append(np.array([value,np.clip((b[1]-a[1,0]*value)/max(a[1,1],1e-15),0,2)]))
        candidates.append(np.array([np.clip((b[0]-a[0,1]*value)/max(a[0,0],1e-15),0,2),value]))
    return min(candidates,key=lambda v:float(v@a@v-2*b@v))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--source-rgb-run',type=Path,default=Path('prn_lit_gray_adapt/run_20261028_052647_UTC'))
    args=p.parse_args();root=args.run_dir.resolve();source=args.source_rgb_run.resolve()
    if root.exists():raise FileExistsError('Calibration already attempted')
    summary_rgb=json.loads((source/'summary.json').read_text());source_plan=json.loads((source/'plan.json').read_text())
    if summary_rgb['status']!='completed' or sha256(source/'best.pt')!=SOURCE_SHA:raise ValueError('Exact completed RGB source required')
    torch.manual_seed(2026);device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_checkpoint(source/'best.pt',device,initialize_from_rgb=True);model.requires_grad_(False)
    dataset=LitGrayDataset('MovieRenders','images',gray_manifest=source_plan['gray_manifest'],source_plan=source_plan['source_plan'])
    if sha256(Path(source_plan['gray_manifest']))!=shared.MANIFEST_SHA:raise ValueError('Accepted gray manifest changed')
    plan=copy.deepcopy(source_plan)
    plan.update(architecture=ARCHITECTURE,checkpoint=str(source/'best.pt'),checkpoint_sha256=SOURCE_SHA,
        method='bounded_nonnegative_frequency_head_regression_frozen_base',
        source_sha256={f:sha256(Path(__file__).with_name(f)) for f in shared.SOURCES+['prn_texture_preserve.py','calibrate_prn_frequency_heads.py']},
        source_rgb_run=str(source),source_rgb_summary_sha256=sha256(source/'summary.json'),
        training={'fit_views':249,'base_network_frozen':True,'trainable_coefficients':6,'bounds':[0.,2.],
                  'objective':'equal-view-weighted unclipped editable RGB squared residual','validation_used_for_fit':False,'monitored_used_for_fit':False},
        selection='One fixed train-only solution; validation/monitored evaluation only, no parameter selection from them')
    for role,ids in plan['sample_ids'].items():
        if [dataset.samples[i]['sample_id'] for i in plan['indices'][role]]!=ids:raise ValueError('Frozen sample roles changed')
    if sha256(Path('Truck/Truck.obj'))!=plan['obj_sha256'] or sha256(Path('material_alignment/verified_mapping.json'))!=plan['mapping_sha256']:
        raise ValueError('Verified mesh/material mapping changed')
    root.mkdir(parents=True,exist_ok=False);write_json(root/'plan.json',plan)
    from renderer import DifferentiableRenderer
    first=dataset[plan['indices']['train'][0]]
    renderer=DifferentiableRenderer('Truck/Truck.obj',device=device,image_size=first['x_ref'].shape[-2:],ue_units_per_obj_unit=100.,
                uv_mode='repeat',material_mapping='material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
    matrices=np.zeros((3,2,2));vectors=np.zeros((3,2));squared=np.zeros(3);fit_ids=[]
    with torch.no_grad():
        for n,index in enumerate(plan['indices']['train']):
            sample=dataset[index];_,inputs,ref,mask,_,_=prepare_view(renderer,sample,device)
            gray=sample['x_gray'][None].to(device);depth=sample['x_d'][None].to(device)
            low=model.low(model.base(inputs,gray,depth));raw_low=model.low(inputs);gray_low=model.low(gray)
            a=(low/raw_low.clamp_min(.05)).clamp(0.,4.)*(inputs-raw_low)
            b=(low/gray_low.clamp_min(.05)).clamp(0.,4.)*(gray-gray_low);target=ref-low
            for channel in range(3):
                av=a[:,channel:channel+1][mask].double();bv=b[:,channel:channel+1][mask].double();yv=target[:,channel:channel+1][mask].double()
                denom=av.numel();aa=float(av.square().sum()/denom);ab=float((av*bv).sum()/denom);bb=float(bv.square().sum()/denom)
                matrices[channel]+=np.array([[aa,ab],[ab,bb]])
                vectors[channel]+=np.array([float((av*yv).sum()/denom),float((bv*yv).sum()/denom)])
                squared[channel]+=float(yv.square().sum()/denom)
            fit_ids.append(sample['sample_id'])
            if n%8==0:shared.progress(root,phase='fitting_train_only_frequency_heads',complete=n+1,expected=249)
    if fit_ids!=plan['sample_ids']['train'] or len(fit_ids)!=249:raise ValueError('Train-only fit coverage changed')
    coeff=np.stack([bounded_two_variable(a,b) for a,b in zip(matrices,vectors)])
    if not np.isfinite(coeff).all():raise ValueError('Nonfinite fitted strengths')
    with torch.no_grad():
        model.texture_strength.copy_(torch.as_tensor(coeff[:,0],device=device,dtype=torch.float32)[None,:,None,None])
        model.lighting_strength.copy_(torch.as_tensor(coeff[:,1],device=device,dtype=torch.float32)[None,:,None,None])
    write_json(root/'head_fit_statistics.json',{'fit_ids':fit_ids,'matrices':matrices.tolist(),'vectors':vectors.tolist(),
                'squared_residual_sum':squared.tolist(),'texture_strength':coeff[:,0].tolist(),'lighting_strength':coeff[:,1].tolist(),
                'base_parameters_changed':False,'validation_or_monitored_fitted':False})
    ids=plan['sample_ids']['validation'][:8]+plan['sample_ids']['monitored'];result={'status':'running','plan_sha256':sha256(root/'plan.json'),
              'architecture':ARCHITECTURE,'training_method':plan['method'],'fit_train_views':249,'source_rgb':{r:summary_rgb['best_'+r] for r in ['validation','monitored']}}
    for role in ['validation','monitored']:
        result['best_'+role]=shared.evaluate(model,renderer,dataset,plan['indices'][role],device,root,'best_'+role,ids)
    cfg={**shared.config(plan,root/'plan.json'),'architecture':ARCHITECTURE,'frequency_kernel':5,'base_rgb_checkpoint_sha256':SOURCE_SHA,
         'training_method':plan['method'],'validation_or_monitored_fitted':False}
    path=root/'best.pt';temporary=path.with_suffix('.tmp')
    torch.save({'model_state_dict':model.state_dict(),'config':cfg,'epoch':0,'plan_sha256':sha256(root/'plan.json')},temporary);temporary.replace(path)
    loaded=torch.load(path,map_location='cpu',weights_only=True)
    if not all(torch.equal(v.detach().cpu(),loaded['model_state_dict'][k]) for k,v in model.state_dict().items()):raise ValueError('Calibrated checkpoint exact reload failed')
    result['texture_response']=response_preflight(model,renderer,dataset[plan['indices']['monitored'][0]],device,True)
    result.update(status='completed',best_epoch=0,best_sha256=sha256(path),checkpoint_exact_reload=True,
                  texture_strength=coeff[:,0].tolist(),lighting_strength=coeff[:,1].tolist(),attack_transfer_validated=False)
    write_json(root/'summary.json',result);shared.progress(root,phase='train_only_frequency_calibration_and_evaluation_completed')


if __name__=='__main__':main()
