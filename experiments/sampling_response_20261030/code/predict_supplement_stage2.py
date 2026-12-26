"""Actual nine-PNG codec forward and frozen 24 proxy scene predictions."""
import os,sys,json
from pathlib import Path
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def main():
    folder=Path(sys.argv[1]);session=folder/'codec_session';gen=load(folder/'generation_status.json');gpu=load(session/'gpu_preflight.json')['chosen']
    assert gpu['physical_index'] in [0,1,2,3]
    os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
    import torch
    from ultralytics import YOLO,__version__
    from ue_codec_client import UECodecClient,decode_bc1
    from lit_gray_dataset import LitGrayDataset
    from renderer import DifferentiableRenderer
    from prn_texture_preserve import load_checkpoint
    from editable_regions import editable_mask,restricted_input,compose_editable
    from localization_math import raster_context
    from uv_sampling import sample_repeat_uv
    from attack_lit_gray_texture import letterbox_tensor
    from attack_losses import all_class_iop_loss,mask_target_box,letterbox_target
    torch.set_num_threads(4);device='cuda:0';torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert gen['status']=='completed_three_supplemental_finite_pairs_pending_codec' and gen['checkpoint_state_unchanged']
    assert all(sha(f)==h for f,h in gen['bound_dependencies'].items())
    bound=dict(gen['bound_dependencies']);bound[str(folder/'generation_status.json')]=sha(folder/'generation_status.json')
    for p in [Path(__file__),R/'ue_codec_client.py',R/'ue_codec_online_editor.py']:bound[str(p)]=sha(p)
    report={'status':'encoding_seven_supplement_pngs','pid':os.getpid(),'method_manifest':str(folder/'method_manifest.json'),'method_manifest_sha256':gen['method_manifest_sha256'],
        'checkpoint_sha256':gen['checkpoint_sha256'],'prn_updates':0,'optimizer_steps':0,'final6_images_read':0,'rows':[],'codec_records':[],
        'bound_dependencies':bound,'protocol_sha256':sha(S/'SUPPLEMENTAL_STAGED_PROTOCOL_20261030.md'),'finite_sign_checks':[]}
    reportfile=folder/'predictions.json';save(reportfile,report)
    try:
        client=UECodecClient(session);paths={'anchor':gen['anchor_png']}
        for r in gen['rows']:
            for v,t in r['textures'].items():paths[r['sample_id']+'_'+v]=t['png']
        assert len(paths)==7;chains={}
        for key,path in paths.items():
            client.encode_png(path);resp=client.last_response;meta=resp['metadata']
            assert meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['encoder']=='UE5 Oodle Texture' and meta['oodle_rdo']==0 and meta['oodle_effort']==20 and len(meta['mips'])==10
            chain=[]
            for i,m in enumerate(meta['mips']):
                assert m['index']==i and m['width']==m['height']==max(1,512//2**i) and m['bytes']==Path(m['file']).stat().st_size
                bound[m['file']]=sha(m['file']);chain.append(decode_bc1(Path(m['file']).read_bytes(),m['width'],m['height']).to(device))
            if key=='anchor':
                old=load(R/'codec_multiview_control/a83993c8559d23b0_ordinary_adam/codec_session/responses/000000.json')
                assert all(sha(a['file'])==sha(b['file']) for a,b in zip(meta['mips'],old['metadata']['mips']))
            chains[key]=chain;bound[path]=sha(path)
            req=session/'requests'/f'{client.next_id-1:06d}.json';response=session/'responses'/f'{client.next_id-1:06d}.json'
            bound[str(req)]=sha(req);bound[str(response)]=sha(response)
            report['codec_records'].append({'key':key,'request':str(req),'response':str(response),'png_sha256':sha(path),'mip_sha256':[sha(m['file']) for m in meta['mips']]});save(reportfile,report)
        assert client.next_id==7
        modelpath=R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt';weights=R/'yolov8x.pt'
        assert sha(modelpath)==gen['checkpoint_sha256'] and __version__=='8.4.183'
        model=load_checkpoint(modelpath,device);model.requires_grad_(False);before={k:v.cpu().clone() for k,v in model.state_dict().items()}
        detector=YOLO(str(weights)).model.float().to(device).eval();detector.requires_grad_(False)
        data=LitGrayDataset(R/'MovieRenders',R/'images',gray_manifest=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json',source_plan=R/'prn_region_adapt/run_20261026_aligned/plan.json',ue_units_per_obj_unit=100.)
        renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
        output=folder/'proxy_images';output.mkdir(exist_ok=False)
        def export(x,p):
            a=(x[0].cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8);Image.fromarray(a).save(p)
            return torch.from_numpy(a).permute(2,0,1)[None].float().to(device)/255
        report['status']='running_frozen18_supplement_proxy_predictions';save(reportfile,report)
        for r in gen['rows']:
            sid=r['sample_id'];s=data[int(sid)];assert s['sample_id']==sid;losses={}
            with torch.no_grad():context=raster_context(renderer,s['camera_params']['eye'][None].to(device),s['camera_params']['at'][None].to(device))
            region=editable_mask(context['regions']['editable_mask'],s['mask'][None].to(device))
            maskfile=output/(sid+'_editable_mask.npy');np.save(maskfile,region[0,0].cpu().numpy().astype(np.uint8))
            target=letterbox_target(mask_target_box(s['mask']),(1080,1920),640).to(device)
            for method,level in [('baseline_mip0',0),('corrected',r['level'])]:
                for v in ['anchor','descent','ascent']:
                    key='anchor' if v=='anchor' else sid+'_'+v
                    with torch.no_grad():
                        raw=sample_repeat_uv(chains[key][level],context['uv'])[...,0,:].permute(0,3,1,2)*context['regions']['alpha']
                        inputs=restricted_input(raw,s['x_ref'][None].to(device),region,context['regions']['alpha'])
                        prediction=model(inputs,s['x_gray'][None].to(device),s['x_d'][None].to(device));scene=compose_editable(prediction,s['x_ref'][None].to(device),region)
                        prefix=output/(sid+'_'+method+'_'+v);scene_png=Path(str(prefix)+'_scene.png');input_png=Path(str(prefix)+'_input.png')
                        quantized=export(scene,scene_png);export(inputs,input_png)
                        cls,iou,_,_,_=all_class_iop_loss(detector(letterbox_tensor(quantized,640)),target,80,.6,.45);value=float(cls+.01*iou)
                    losses[method,v]=value
                    report['rows'].append({'sample_id':sid,'variant':v,'method':method,'level':level,'scene_png':str(scene_png),'scene_sha256':sha(scene_png),
                        'input_png':str(input_png),'input_sha256':sha(input_png),'editable_mask':str(maskfile),'editable_mask_sha256':sha(maskfile),
                        'texture_png_sha256':sha(paths[key]),'quantized_scene_gpu_loss':value});save(reportfile,report)
            descent=losses['corrected','descent']-losses['corrected','anchor'];ascent=losses['corrected','ascent']-losses['corrected','anchor']
            report['finite_sign_checks'].append({'sample_id':sid,'descent_delta':descent,'ascent_delta':ascent,'passed':descent<-.1 and ascent>.1});save(reportfile,report)
            if not report['finite_sign_checks'][-1]['passed']:
                assert all(sha(k)==h for k,h in bound.items())
                report.update(status='rejected_independent_proxy_finite_direction',all_proxy_finite_directions_passed=False,checkpoint_state_unchanged=all(torch.equal(v.cpu(),before[k]) for k,v in model.state_dict().items()),remaining_independent_predictions_skipped=True)
                save(reportfile,report);return
            del context,region,raw,inputs,prediction,scene,quantized;torch.cuda.empty_cache();print('proxy',sid,descent,ascent,flush=True)
        assert len(report['rows'])==18 and all(torch.equal(v.cpu(),before[k]) for k,v in model.state_dict().items()) and all(sha(f)==h for f,h in bound.items())
        report.update(status='completed_frozen_finite_proxy_predictions',all_proxy_finite_directions_passed=all(x['passed'] for x in report['finite_sign_checks']),checkpoint_state_unchanged=True)
        save(reportfile,report)
    except Exception as e:
        report.update(status='failed_actual_codec_or_proxy_preserve_no_retry',error=repr(e));save(reportfile,report);raise
if __name__=='__main__':main()
