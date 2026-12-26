"""Read-only cached pre/post-PRN sampler localization; zero new UE frames."""
import os,sys,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration')
sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha

def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def main():
    if '--worker' not in sys.argv:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC');out=R/'sampling_response_branch/resident_runs'/stamp;out.mkdir(parents=True,exist_ok=False)
        (R/'sampling_resident_localization_latest.txt').write_text(str(out))
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONPATH=str(R/'tools/editable_response_cpu_20261029'))
        with (out/'worker.log').open('x') as log:
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(out)],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'pid':child.pid,'out':str(out),'detached':True}));return
    out=Path(sys.argv[sys.argv.index('--worker')+1]);sources={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('localization_math_resident.py'),R/'SAMPLING_DIFFERENCE_LOCALIZATION_PROTOCOL_20261029.md',R/'renderer.py',R/'uv_sampling.py',R/'editable_regions.py',R/'prn_texture_preserve.py',R/'lit_gray_dataset.py',R/'dataset.py']}
    report={'status':'starting_cached_sampler_localization','pid':os.getpid(),'session_id':os.getsid(0),'sources':sources,
      'new_ue_frames':0,'prn_updates':0,'optimizer_steps':0,'final6_images_read':0,
      'ue_per_fragment_mip_usage_measured':False,'ue_runtime_sampler_or_residency_measured':False,
      'methods':['baseline_mip0','resident_base_mip'],'comparisons':[],'footprints':[],'baseline_reproduction':[],
      'limits':'Diagnostic alternatives only, not an accepted correction. LOD is an analytic proxy-footprint estimate, not actual UE mip selection. Nearest isotropic mip ignores UE anisotropy/bias; linear-filter alternative changes sampling color domain only. Raw input is unlit. No model fit or fresh response/final validation access.'}
    save(out/'review.json',report)
    try:
        cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        choices=[x.split(',') for x in cards.splitlines() if int(x.split(',')[2])<100 and int(x.split(',')[3])>=14000 and x.split(',')[1].strip() not in apps]
        choices=[x for x in choices if int(x[0])==1];choices.sort(key=lambda x:-int(x[3]));assert choices,'No idle GPU; no allocations or interference'
        gpu=choices[0];os.environ['CUDA_VISIBLE_DEVICES']=gpu[1].strip()
        import torch
        from scipy.ndimage import minimum_filter,uniform_filter
        from lit_gray_dataset import LitGrayDataset
        from renderer import DifferentiableRenderer
        from editable_regions import editable_mask,restricted_input,compose_editable
        from prn_texture_preserve import load_checkpoint
        from ue_codec_client import decode_bc1
        from localization_math_resident import raster_context,sample
        torch.set_num_threads(4);torch.cuda.set_device('cuda:0');device='cuda:0'
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        modelpath=R/'prn_frequency_head_calibration/run_20261028_075551_UTC/best.pt';assert sha(modelpath)=='a78ef4cd3065d5920988490d0796deac6df5f468db5f510cddc24ca5062ebfea'
        model=load_checkpoint(modelpath,device);model.requires_grad_(False);initial={k:v.cpu().clone() for k,v in model.state_dict().items()}
        report.update(physical_gpu=int(gpu[0]),gpu_uuid=gpu[1].strip(),gpu_admission=cards,checkpoint_sha256=sha(modelpath));save(out/'review.json',report)
        O=R/'codec_multiview_control/a83993c8559d23b0_ordinary_adam';F=B/'coarse_delta_control/20261029_104944_120544_UTC'
        oldnative=B/'codec_multiview_native/20261029_050035_999843_UTC/multiview_actual_ue_final_review.json';old=load(oldnative)
        coarse=load(F/'response_evaluation_json_scalar_recovery/review.json')
        report['cached_sources']={str(oldnative):sha(oldnative),str(F/'response_evaluation_json_scalar_recovery/review.json'):sha(F/'response_evaluation_json_scalar_recovery/review.json')}
        mips={};report['actual_codec_inputs']={}
        for key,session,n in [('base',O/'codec_session',0),('old_final',O/'codec_session',258),('free_delta',F/'codec_proxy_session',1),('coarse_delta',F/'codec_proxy_session',2)]:
            req=session/'requests'/f'{n:06d}.json';resp=session/'responses'/f'{n:06d}.json';a=load(req);b=load(resp);meta=b['metadata']
            assert b['png_sha256']==a['png_sha256']==sha(a['png']) and b['request_sha256']==sha(req)
            assert meta['pixel_format']=='PF_DXT1' and meta['srgb'] and meta['encoder']=='UE5 Oodle Texture' and len(meta['mips'])==10
            chain=[];records=[]
            for level,x in enumerate(meta['mips']):
                assert x['index']==level and Path(x['file']).stat().st_size==x['bytes']
                chain.append(decode_bc1(Path(x['file']).read_bytes(),x['width'],x['height']).to(device))
                records.append({'file':x['file'],'sha256':sha(x['file']),'width':x['width'],'height':x['height']})
            mips[key]=chain;report['actual_codec_inputs'][key]={'request_file':str(req),'request_sha256':sha(req),'response_file':str(resp),'response_sha256':sha(resp),'png_sha256':a['png_sha256'],'mips':records}
        other=load(F/'codec_proxy_session/responses/000000.json')
        assert all(sha(x['file'])==report['actual_codec_inputs']['base']['mips'][i]['sha256'] for i,x in enumerate(other['metadata']['mips']))
        data=LitGrayDataset(R/'MovieRenders',R/'images',gray_manifest=R/'ue_transfer/lit_gray_dataset/region_subset_mixed_linux_20261027/manifest.json',source_plan=R/'prn_region_adapt/run_20261026_aligned/plan.json',ue_units_per_obj_unit=100.)
        renderer=DifferentiableRenderer(R/'Truck/Truck.obj',device=device,image_size=(1080,1920),ue_units_per_obj_unit=100.,uv_mode='repeat',material_mapping=R/'material_alignment/verified_mapping.json').to(device).eval();renderer.requires_grad_(False)
        cases={}
        def image_record(x):return {'png':x['png'],'png_sha256':x['png_sha256']}
        for sid in dict.fromkeys(x['sample_id'] for x in old['rows']):
            if sid=='2616':continue
            a=next(x for x in old['rows'] if x['sample_id']==sid and x['variant']=='initial');b=next(x for x in old['rows'] if x['sample_id']==sid and x['variant']=='final')
            cases[sid]=[{'label':'old_initial_final','anchor_key':'base','changed_key':'old_final','ue_anchor':image_record(a['actual_ue']),'ue_changed':image_record(b['actual_ue']),
              'cached_proxy_anchor':image_record(a['coded_prn']),'cached_proxy_changed':image_record(b['coded_prn'])}]
        for sid in ['4560','0007']:
            a=next(x for x in coarse['rows'] if x['sample_id']==sid and x['variant']=='anchor');cases[sid]=[]
            for variant in ['free_delta','coarse_delta']:
                b=next(x for x in coarse['rows'] if x['sample_id']==sid and x['variant']==variant)
                cases[sid].append({'label':'coarse_control_'+variant,'anchor_key':'base','changed_key':variant,'ue_anchor':image_record(a['actual_ue']),'ue_changed':image_record(b['actual_ue']),
                    'cached_proxy_anchor':image_record(a['coded_prn']),'cached_proxy_changed':image_record(b['coded_prn'])})
        cases={sid:cases[sid] for sid in ['4386','0007','1532']}
        drawfile=R/'sampling_response_branch/draw_diagnostics/20261030_014424_UTC/draw_metadata_review.json'
        draw=load(drawfile);assert draw['status']=='completed_three_draw_metadata_pending_actual_visual_and_interpretation'
        resident_levels={x['sample_id']:int(round(np.log2(512/x['last_rhi_width_quantiles'][1]))) for x in draw['rows']}
        assert resident_levels=={'4386':0,'0007':2,'1532':2}
        report['actual_draw_metadata_sha256']=sha(drawfile);report['observed_resident_base_mips']=resident_levels
        report['limits']='Development only; actual observed bound RHI residency floor applied as sole input sampling change. No per-fragment implicit LOD, anisotropy or view bias correction; not an accepted response correction. Final6 and response-validation outputs unopened.'
        def read(x):
            assert sha(x['png'])==x['png_sha256']
            with Image.open(x['png']) as im:return np.array(im.convert('RGB'),dtype=np.float32)/255
        def export(x,path):
            array=(x[0].cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8);Image.fromarray(array).save(path);return array.astype(np.float32)/255
        def bands(x):
            low5=uniform_filter(x,size=(5,5,1),mode='mirror');low31=uniform_filter(x,size=(31,31,1),mode='mirror')
            return {'raw':x,'coarse_color':low31,'structure':low5-low31,'fine_texture':x-low5}
        def metrics(a,b,mask):
            a=a[mask].astype(np.float64).ravel();b=b[mask].astype(np.float64).ravel();aa=float(np.dot(a,a));bb=float(np.dot(b,b));ab=float(np.dot(a,b))
            return {'actual_rms':float(np.sqrt(aa/len(a))),'proxy_rms':float(np.sqrt(bb/len(b))),'cosine':ab/max(np.sqrt(aa*bb),1e-20),
                'relative_l2_error':float(np.sqrt(np.dot(a-b,a-b)/max(aa,1e-20))),'error_mae':float(np.abs(a-b).mean())}
        count=0
        for sid,pairs in cases.items():
            s=data[int(sid)];assert s['sample_id']==sid
            with torch.no_grad():context=raster_context(renderer,s['camera_params']['eye'][None].to(device),s['camera_params']['at'][None].to(device))
            context['observed_resident_base_mip']=resident_levels[sid]
            region=editable_mask(context['regions']['editable_mask'],s['mask'][None].to(device))
            rawmask=region[0,0].cpu().numpy().astype(np.uint8);mask=minimum_filter(rawmask,size=31,mode='constant',cval=0).astype(bool);assert mask.sum()>0
            np.save(out/(sid+'_editable_interior15.npy'),mask.astype(np.uint8))
            lod=context['lod'][0].cpu().numpy()[mask];major=context['major_footprint'][0].cpu().numpy()[mask];minor=context['minor_footprint'][0].cpu().numpy()[mask]
            distance=float(data.samples[int(sid)]['info']['camera_distance']);dist='near' if distance<1000 else ('middle' if distance<2000 else 'far')
            report['footprints'].append({'sample_id':sid,'distance':distance,'distance_group':dist,'editable_interior_pixels':int(mask.sum()),
                'proxy_isotropic_lod_quantiles':np.quantile(lod,[0,.25,.5,.75,1]).tolist(),'major_minor_ratio_quantiles':np.quantile(major/np.maximum(minor,1e-6),[.25,.5,.75,.95]).tolist(),
                'nearest_mip_fractions':{str(i):float(np.mean(np.floor(lod+.5)==i)) for i in range(10)},'actual_ue_mip_usage_measured':False})
            if count==0:
                with torch.no_grad():prod,_=renderer(mips['base'][0],s['camera_params']['eye'][None].to(device),s['camera_params']['at'][None].to(device),return_regions=True);ours=sample(mips['base'],context,'baseline_mip0')
                maximum=float((prod-ours).abs()[region.expand_as(prod)].max());assert maximum<=1e-5,('Raw baseline mismatch',maximum)
                u=context['uv'][...,0,:];face=context['face'];valid=(face[:,:,:-1]==face[:,:,1:])&(face[:,:,:-1]>=0)&region[:,0,:,:-1]&region[:,0,:,1:]
                observed=u[:,:,1:]-u[:,:,:-1];analytic=(context['dux'][:,:,1:]+context['dux'][:,:,:-1])/2
                error=float(((observed-analytic)[valid].square().sum()/observed[valid].square().sum().clamp_min(1e-20)).sqrt())
                assert error<.03,('Analytic derivative mismatch',error)
                report['independent_path_smoke']={'raw_mip0_max_error':maximum,'uv_derivative_relative_rms_error':error,'checked_same_face_neighbor_pairs':int(valid.sum())}
            keys=sorted({x[k] for x in pairs for k in ['anchor_key','changed_key']});values={}
            for mode in report['methods']:
                values[mode]={}
                for key in keys:
                    with torch.no_grad():
                        raw=sample(mips[key],context,mode);inputs=restricted_input(raw,s['x_ref'][None].to(device),region,context['regions']['alpha'])
                        prediction=model(inputs,s['x_gray'][None].to(device),s['x_d'][None].to(device));scene=compose_editable(prediction,s['x_ref'][None].to(device),region)
                    rawfile=out/(sid+'_'+mode+'_'+key+'_input.png');predfile=out/(sid+'_'+mode+'_'+key+'_scene.png')
                    values[mode][key]={'raw_input':export(inputs,rawfile),'frozen_prn':export(scene,predfile),'raw_file':str(rawfile),'scene_file':str(predfile)}
            for pair in pairs:
                for field,key in [('cached_proxy_anchor',pair['anchor_key']),('cached_proxy_changed',pair['changed_key'])]:
                    oldimage=read(pair[field]);new=values['baseline_mip0'][key]['frozen_prn'];diff=np.abs(new-oldimage)
                    record={'sample_id':sid,'pair':pair['label'],'field':field,'max_channel_error':float(diff.max()),'mean_channel_error':float(diff.mean()),'different_pixels':int(np.any(diff>0,axis=-1).sum())}
                    report['baseline_reproduction'].append(record)
                    assert record['max_channel_error']<=1/255+1e-7 and record['mean_channel_error']<=1e-6,('Cached baseline did not reproduce',record)
                actual=bands(read(pair['ue_changed'])-read(pair['ue_anchor']))
                for mode in report['methods']:
                    for stage in ['raw_input','frozen_prn']:
                        delta=bands(values[mode][pair['changed_key']][stage]-values[mode][pair['anchor_key']][stage])
                        for band in actual:
                            report['comparisons'].append({'sample_id':sid,'distance_group':dist,'pair':pair['label'],'method':mode,'stage':stage,'band':band,
                                'actual_anchor_sha256':pair['ue_anchor']['png_sha256'],'actual_changed_sha256':pair['ue_changed']['png_sha256'],
                                'proxy_anchor_file':values[mode][pair['anchor_key']]['raw_file' if stage=='raw_input' else 'scene_file'],
                                'proxy_changed_file':values[mode][pair['changed_key']]['raw_file' if stage=='raw_input' else 'scene_file'],**metrics(actual[band],delta[band],mask)})
            count+=1;report['status']='running_cached_prepost_response';save(out/'review.json',report);print(sid,len(report['comparisons']),flush=True)
        assert count==3 and len(report['comparisons'])==64
        assert all(torch.equal(v.cpu(),initial[k]) for k,v in model.state_dict().items()) and sha(modelpath)==report['checkpoint_sha256']
        assert all(sha(p)==h for p,h in sources.items())
        report.update(status='completed_development_residency_floor_diagnosis_pending_interpretation',checkpoint_state_unchanged=True)
        save(out/'review.json',report);print(out,flush=True)
    except Exception as e:
        report.update(status='failed_preserve_cached_diagnostic',error=repr(e));save(out/'review.json',report);raise

if __name__=='__main__':main()
