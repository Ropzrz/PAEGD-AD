"""Detached one-shot gradients under frozen residency rule. No optimizer steps."""
import sys,os,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def main():
    stage1=Path((R/'sampling_supplement_stage1_latest.txt').read_text().strip())
    assert load(stage1/'stage1_contract_review.json')['status']=='passed_stage1_and_user_contract_ready_for_conditional_stage2'
    if '--worker' not in sys.argv:
        out=S/'supplement_stage2'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out.mkdir(parents=True,exist_ok=False)
        (R/'sampling_supplement_stage2_latest.txt').write_text(str(out))
        with (out/'generator.log').open('x') as f:
            env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(out)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'pid':p.pid,'out':str(out),'detached':True}));return
    out=Path(sys.argv[-1]);report={'status':'preflight_one_shot_finite_texture_generation','pid':os.getpid(),'optimizer_steps':0,'prn_updates':0,'final6_images_read':0,'rows':[]}
    save(out/'generation_status.json',report)
    try:
        # Explicit GPU1 selection requested by user, refreshed immediately before allocation.
        cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
        available=[x.split(',') for x in cards.splitlines() if int(x.split(',')[3])>=15500]
        available.sort(key=lambda x:(int(x[2])>=100,int(x[0])!=1,-int(x[3])))
        assert available,'No authorized GPU meets capacity; preserve without allocations or automatic retry'
        raw=available[0]
        os.environ['CUDA_VISIBLE_DEVICES']=raw[1].strip()
        import torch
        import torch.nn.functional as F
        from ultralytics import YOLO,__version__
        from lit_gray_dataset import LitGrayDataset
        from renderer import DifferentiableRenderer
        from editable_regions import editable_mask,restricted_input,compose_editable
        from prn_texture_preserve import load_checkpoint
        from attack_lit_gray_texture import letterbox_tensor
        from attack_losses import mask_target_box,letterbox_target,all_class_iop_loss
        from ue_codec_client import decode_bc1
        from localization_math import raster_context
        from uv_sampling import sample_repeat_uv
        from supplement_delta import write_pair
        torch.set_num_threads(4);device='cuda:0';torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        modelpath=R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt';weights=R/'yolov8x.pt'
        assert sha(modelpath)=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
        assert sha(weights)=='3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8' and __version__=='8.4.183'
        bound={str(p):sha(p) for p in [Path(__file__),S/'finite_delta.py',S/'supplement_delta.py',S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md',stage1/'stage1_contract_review.json',S/'RESIDENT_METHOD_FREEZE_20261030.md',R/'SAMPLING_DRAW_RESPONSE_PROTOCOL_20261030.md',S/'localization_math.py',R/'renderer.py',R/'uv_sampling.py',R/'editable_regions.py',modelpath,weights]}
        methodfile=out/'method_manifest.json';method={'status':'frozen_resident_base_mip_rule_before_independent_responses','bound_dependencies':bound,
            'method_file':str(S/'RESIDENT_METHOD_FREEZE_20261030.md'),'rule':'distance<1000 mip0 otherwise mip2','levels':{'3365':0,'2128':2,'1636':2},
            'development_review':str(S/'resident_runs/20261030_044544_UTC/review.json'),'development_review_sha256':sha(S/'resident_runs/20261030_044544_UTC/review.json'),
            'ste':'area average-pool to selected mip; not actual UE codec derivative','source_checkpoint_sha256':sha(modelpath),'new_final_holdout_images_read':0}
        save(methodfile,method);bound[str(methodfile)]=sha(methodfile)
        # This is a copy of bytes, not a new quantization of the original PNG.
        anchor=R/'codec_multiview_control/a83993c8559d23b0_ordinary_adam/attack/texture_initial.png'
        assert sha(anchor)=='bef1e7e2ea0f3ac9856844370500d63d00d86eeae9904e2c736c556378043c4f'
        anchorcopy=out/'anchor.png';anchorcopy.write_bytes(anchor.read_bytes())
        responsefile=R/'codec_multiview_control/a83993c8559d23b0_ordinary_adam/codec_session/responses/000000.json';response=load(responsefile)
        assert response['png_sha256']==sha(anchorcopy) and len(response['metadata']['mips'])==10
        mips=[]
        for i,m in enumerate(response['metadata']['mips']):
            assert m['index']==i and m['width']==max(1,512//2**i)
            bound[m['file']]=sha(m['file']);mips.append(decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(device))
        bound[str(responsefile)]=sha(responsefile)
        model=load_checkpoint(modelpath,device);model.requires_grad_(False)
        model_before={k:v.cpu().clone() for k,v in model.state_dict().items()}
        detector=YOLO(str(weights)).model.float().to(device).eval();detector.requires_grad_(False)
        data=LitGrayDataset(R/'MovieRenders',R/'images',gray_manifest=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json',source_plan=R/'prn_region_adapt/run_20261026_aligned/plan.json',ue_units_per_obj_unit=100.)
        renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
        with Image.open(anchorcopy) as im:array=np.array(im.convert('RGB'),copy=True)
        initial=torch.from_numpy(array).permute(2,0,1)[None].float().to(device)/255
        report.update(status='running_one_shot_finite_texture_gradients',physical_gpu=int(raw[0]),gpu_uuid=raw[1].strip(),checkpoint_sha256=sha(modelpath),method_manifest_sha256=sha(methodfile),bound_dependencies=bound,anchor_png=str(anchorcopy),anchor_sha256=sha(anchorcopy));save(out/'generation_status.json',report)
        for sid,level in method['levels'].items():
            s=data[int(sid)];assert s['sample_id']==sid
            with torch.no_grad():context=raster_context(renderer,s['camera_params']['eye'][None].to(device),s['camera_params']['at'][None].to(device))
            region=editable_mask(context['regions']['editable_mask'],s['mask'][None].to(device))
            t=initial.clone().requires_grad_(True);pooled=F.avg_pool2d(t,2**level) if level else t
            coded=mips[level]+(pooled-pooled.detach())
            raw=sample_repeat_uv(coded,context['uv'])[...,0,:].permute(0,3,1,2)*context['regions']['alpha']
            inputs=restricted_input(raw,s['x_ref'][None].to(device),region,context['regions']['alpha'])
            pred=model(inputs,s['x_gray'][None].to(device),s['x_d'][None].to(device));scene=compose_editable(pred,s['x_ref'][None].to(device),region)
            target=letterbox_target(mask_target_box(s['mask']),(1080,1920),640).to(device)
            cls,iou,_,_,_=all_class_iop_loss(detector(letterbox_tensor(scene,640)),target,80,.6,.45)
            loss=cls+.01*iou;gradient=torch.autograd.grad(loss,t)[0];assert torch.isfinite(gradient).all()
            g=gradient.detach().cpu()[0].permute(1,2,0).numpy();gradientfile=out/(sid+'_anchor_gradient.npy');np.save(gradientfile,g)
            textures=write_pair(out/('textures_'+sid),anchorcopy,g)
            maskfile=out/(sid+'_editable_mask.npy');np.save(maskfile,region[0,0].cpu().numpy().astype(np.uint8))
            report['rows'].append({'sample_id':sid,'level':level,'anchor_proxy_continuous_loss':float(loss.detach()),'gradient_file':str(gradientfile),'gradient_sha256':sha(gradientfile),
                'gradient_rms':float(np.sqrt(np.mean(g.astype(np.float64)**2))),'editable_mask':str(maskfile),'editable_mask_sha256':sha(maskfile),'textures':textures})
            save(out/'generation_status.json',report);print('finite textures',sid,flush=True)
            del context,region,t,pooled,coded,raw,inputs,pred,scene,loss,gradient,cls,iou;torch.cuda.empty_cache()
        assert len(report['rows'])==3 and all(torch.equal(v.cpu(),model_before[k]) for k,v in model.state_dict().items())
        assert all(sha(f)==h for f,h in bound.items())
        report.update(status='completed_three_supplemental_finite_pairs_pending_codec',checkpoint_state_unchanged=True);save(out/'generation_status.json',report)
    except Exception as e:
        report.update(status='failed_finite_texture_generation_preserve_no_retry',error=repr(e));save(out/'generation_status.json',report);raise
if __name__=='__main__':main()
