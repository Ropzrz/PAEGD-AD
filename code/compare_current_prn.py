"""Compare the current calibrated PRN against the same sample's existing UE capture."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
if ROOT.name == 'code' and (ROOT.parent/'project.py').is_file():
    ROOT=ROOT.parent
MODEL=ROOT/'experiments/legacy_runs/prn_frequency_head_calibration/run_20261028_075551_UTC'
EXPECTED='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id',help='Actual sample folder ID, e.g.4386 (not dataset row index)')
    p.add_argument('--gpu',choices=['auto','0','1','2','3'],default='auto',help='Physical GPU; admission only, no process preemption')
    p.add_argument('--list-ids',action='store_true')
    a=p.parse_args();os.chdir(ROOT)
    plan=load(MODEL/'plan.json')
    roles={sid:role for role,ids in plan['sample_ids'].items() for sid in ids}
    if a.list_ids:
        for role,ids in plan['sample_ids'].items():print(role+' ('+str(len(ids))+'): '+','.join(ids))
        return
    if not a.id or not a.id.isdigit():p.error('--id must be a numeric sample folder ID')
    sid=str(int(a.id)).zfill(4)
    if sid not in roles:
        p.error('ID '+sid+' has no accepted lit-gray input. Use --list-ids for the313 supported IDs; no old-gray fallback.')
    checkpoint=MODEL/'best.pt'
    if sha(checkpoint)!=EXPECTED:raise ValueError('Current checkpoint identity changed')
    cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    candidates=[]
    for row in cards.splitlines():
        index,uuid,free=[x.strip() for x in row.split(',')]
        if (a.gpu=='auto' or index==a.gpu) and int(index) in range(4) and int(free)>=6000:
            candidates.append({'index':int(index),'uuid':uuid,'free_mib':int(free)})
    if not candidates:raise RuntimeError('No authorized GPU has6000MiB free. No other process stopped. Try later or choose another physical GPU.')
    card=max(candidates,key=lambda c:c['free_mib'])
    os.environ['CUDA_VISIBLE_DEVICES']=card['uuid']
    print('Using physical GPU '+str(card['index'])+'; free MiB='+str(card['free_mib']),flush=True)
    import torch
    from PIL import Image,ImageDraw
    from lit_gray_dataset import LitGrayDataset
    from prn_texture_preserve import load_checkpoint
    from renderer import DifferentiableRenderer
    from editable_regions import render_editable_scene,masked_mae
    from audit_prn import tensor_image
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    manifest=Path(plan['gray_manifest']);source_plan=Path(plan['source_plan'])
    if sha(manifest)!=plan['gray_manifest_sha256'] or sha(source_plan)!=plan['source_plan_sha256']:
        raise ValueError('Frozen data or source plan changed')
    if sha(ROOT/'Truck/Truck.obj')!=plan['obj_sha256'] or sha(ROOT/'material_alignment/verified_mapping.json')!=plan['mapping_sha256']:
        raise ValueError('Mesh/material mapping changed')
    data=LitGrayDataset(ROOT/'MovieRenders',ROOT/'images',gray_manifest=manifest,source_plan=source_plan,ue_units_per_obj_unit=100.)
    matches=[i for i,s in enumerate(data.samples) if s['sample_id']==sid]
    if len(matches)!=1:raise ValueError('Expected one exact sample folder: '+sid)
    index=matches[0];sample=data[index]
    model=load_checkpoint(checkpoint,device);model.requires_grad_(False)
    h,w=sample['x_ref'].shape[-2:]
    renderer=DifferentiableRenderer(ROOT/'Truck/Truck.obj',device=device,image_size=(h,w),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=ROOT/'material_alignment/verified_mapping.json').to(device).eval()
    with torch.inference_mode():
        scene,_,mask,_=render_editable_scene(renderer,model,sample['texture'][None].to(device),sample,device)
        error=float(masked_mae(scene,sample['x_ref'][None].to(device),mask))
        prediction=tensor_image(scene[0].cpu())
    ref_path=data.samples[index]['files']['x_ref']
    with Image.open(ref_path) as im:reference=im.convert('RGB').copy()
    assert prediction.size==reference.size==(w,h)
    out=ROOT/'experiments/legacy_runs/prn_manual_comparisons'/(sid+'_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC'))
    out.mkdir(parents=True,exist_ok=False)
    prediction.save(out/'prn.png');reference.save(out/'ue.png')
    panel=Image.new('RGB',(w*2,h+58),(24,24,24));draw=ImageDraw.Draw(panel)
    panel.paste(prediction,(0,34));panel.paste(reference,(w,34))
    draw.text((12,10),'CURRENT PRN | ID '+sid+' | '+roles[sid],fill='white')
    draw.text((w+12,10),'UE ORIGINAL CAPTURE | same sample texture and camera',fill='white')
    draw.text((12,h+40),'Compare Body/Box. PRN background/glass/wheels are fixed reference pixels. No new UE rendering or attack optimization.',fill='white')
    panel.save(out/'comparison.png')
    texture_path=data.samples[index]['texture_path']
    result={'sample_id':sid,'role':roles[sid],'dataset_row_index':index,'selected_gpu':card,
        'checkpoint':str(checkpoint),'checkpoint_sha256':EXPECTED,'model_architecture':plan['architecture'],
        'gray_manifest_sha256':sha(manifest),'gray_png':str(data.gray_files[sid]),'gray_png_sha256':sha(data.gray_files[sid]),
        'original_texture':str(texture_path),'original_texture_sha256':sha(texture_path),'texture_id':sample['texture_id'],
        'ue_reference':str(ref_path),'ue_reference_sha256':sha(ref_path),
        'source_metadata_sha256':sha(data.samples[index]['json_path']),
        'scale':100,'uv_mode':'repeat','editable_slots':[0,3],'editable_mae':error,
        'prn_png_sha256':sha(out/'prn.png'),'ue_png_sha256':sha(out/'ue.png'),
        'comparison_sha256':sha(out/'comparison.png'),'script_sha256':sha(__file__),
        'comparison_png':str(out/'comparison.png'),'output_dir':str(out),
        'limits':'Existing original UE reference for this ID, not a newly rendered image. Uses that sample own original texture, not the shared attack texture. Only visible Body/Box predicted; fixed reference elsewhere. Supported313 accepted gray IDs only; role label shows train/validation/monitored.'}
    (out/'comparison.json').write_text(json.dumps(result,indent=2))
    print('Editable MAE='+str(error),flush=True)
    print('TACO_COMPARE_RESULT='+json.dumps({'sample_id':sid,'output_dir':str(out),'comparison_png':str(out/'comparison.png')}),flush=True)


if __name__=='__main__':main()
