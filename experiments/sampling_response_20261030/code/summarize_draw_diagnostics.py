"""Detached CPU-only organizer bound to one existing supervisor identity."""
import sys,os,json,time,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration');sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def save(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def identity(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[19]
    except FileNotFoundError:return None
def main():
    if '--worker' not in sys.argv:
        out=Path((R/'sampling_draw_diagnostics_latest.txt').read_text().strip());pid=load(out/'launch_supervisor.json')['pid'];start=identity(pid)
        assert start is not None,'Only attach to confirmed live supervisor'
        assert not (out/'organizer_status.json').exists()
        with (out/'organizer.log').open('x') as f:
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1')
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(out),str(pid),start],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'organizer_pid':p.pid,'native_pid':pid,'native_start_ticks':start,'out':str(out),'gpu_used':False}));return
    out=Path(sys.argv[-3]);pid=int(sys.argv[-2]);start=sys.argv[-1]
    state={'status':'waiting_for_bound_native','pid':os.getpid(),'native_pid':pid,'native_start_ticks':start,'gpu_used':False,'source_sha256':sha(__file__)}
    save(out/'organizer_status.json',state)
    try:
        while identity(pid)==start:time.sleep(20)
        native=load(out/'status.json');assert native['status']=='completed_awaiting_quality_and_memory_review',native
        plan=load(out/'plan.json');assert all(sha(f)==h for f,h in plan['bound_dependencies'].items())
        assert all(sha(f)==h for f,h in plan['protected_asset_sha256'].items())
        old=load(B/'codec_multiview_native/20261029_050035_999843_UTC/multiview_actual_ue_final_review.json')
        coarse=load(B/'coarse_delta_control/20261029_104944_120544_UTC/response_evaluation_json_scalar_recovery/review.json')
        rows=[]
        for job in plan['jobs']:
            label=job['label'];sid=job['sample_id'];actual=native['results'][label]
            assert sha(actual['png'])==actual['sha256']
            bindingfile=out/(label+'_texture_binding.json');binding=load(bindingfile)
            assert binding['png_sha256']==job['texture_replay']['png_sha256'] and not binding['assets_saved']
            tracefile=out/(label+'_draw_trace.jsonl');trace=[json.loads(x) for x in tracefile.read_text().splitlines()]
            full=[x for x in trace if x['unscaled_view_width']==1920 and x['unscaled_view_height']==1080]
            assert full,'No full-resolution scene view observed; cannot infer MRQ residency'
            last=full[-32:]
            def quant(key):return np.quantile([x[key] for x in last],[0,.5,1]).tolist()
            if sid=='0007':cached=next(x['actual_ue'] for x in coarse['rows'] if x['sample_id']==sid and x['variant']=='anchor')
            else:cached=next(x['actual_ue'] for x in old['rows'] if x['sample_id']==sid and x['variant']=='initial')
            assert sha(cached['png'])==cached['png_sha256']
            with Image.open(actual['png']) as im:a=np.array(im.convert('RGB'),dtype=np.float64)/255
            with Image.open(cached['png']) as im:b=np.array(im.convert('RGB'),dtype=np.float64)/255
            row={'sample_id':sid,'actual':actual,'binding_sha256':sha(bindingfile),'trace_sha256':sha(tracefile),'trace_records':len(trace),'full_resolution_view_records':len(full),
                'last_full_resolution_views_up_to32':last,'last_view_material_bias_quantiles':quant('view_material_texture_mip_bias'),
                'last_rhi_width_quantiles':quant('rhi_width'),'last_current_mips_quantiles':quant('resource_current_mips'),
                'pre_draw':load(out/(label+'_pre_draw.json')),'post_draw':load(out/(label+'_post_draw.json')),
                'cached_same_png_anchor':cached,'instrumented_vs_cached_full_frame_rms':float(np.sqrt(np.mean((a-b)**2))),
                'instrumented_vs_cached_full_frame_max_error':float(np.abs(a-b).max()),'note':'Historical comparison is descriptive, not a controlled repeat or response acceptance.'}
            rows.append(row)
        report={'status':'completed_three_draw_metadata_pending_actual_visual_and_interpretation','created_utc':datetime.now(timezone.utc).isoformat(),
            'source_sha256':sha(__file__),'plan_sha256':sha(out/'plan.json'),'rows':rows,'new_ue_frames':3,'new_final_holdout_images_read':0,'prn_updates':0,'optimizer_steps':0,
            'actual_per_fragment_mip_usage_measured':False,'limits':'Read-only post-render view callback observes actual bound texture RHI residency and view material bias. Does not prove per-fragment selected mip, exact automatic-bias sampler use or equality of anisotropic reconstruction. Full resolution filter alone does not certify camera pose; actual metadata/visual confirmation remains required.'}
        save(out/'draw_metadata_review.json',report);state.update(status=report['status'],review_sha256=sha(out/'draw_metadata_review.json'))
    except Exception as e:
        state.update(status='failed_organizer_preserve_no_retry',error=repr(e));save(out/'organizer_status.json',state);raise
    save(out/'organizer_status.json',state)
if __name__=='__main__':main()
