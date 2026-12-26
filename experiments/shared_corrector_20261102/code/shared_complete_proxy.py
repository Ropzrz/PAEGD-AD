"""Same BF/I/F PNG/actual mips, full-scene a78 and frozen shared correction metrics."""
from pathlib import Path
import hashlib,json,os,sys,traceback
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
 job=load(sys.argv[1]);gpu=load(job['gpu_preflight']);os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid'];freeze=load(B/'attack_source_freeze.json')
 for p,h in freeze['bindings'].items():assert sha(p)==h,p
 import torch
 import numpy as np
 from PIL import Image
 from shared_attack_proxy import SharedAttackProxy
 from shared_official_metrics import Evaluator
 torch.set_num_threads(4);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 out=Path(job['output']);out.mkdir(exist_ok=False);e=SharedAttackProxy(B/'selected_corrector_freeze.json',job['ids'],test_context_manifest=job.get('test_context_manifest'));measure=Evaluator();result={};bindings=dict(e.bindings)
 with torch.no_grad():
  for condition,entry_path in job['entries'].items():
   bindings[entry_path]=sha(entry_path);entry=load(entry_path);chain=e.chain(entry_path);result[condition]={};folder=out/condition;folder.mkdir()
   for sid in job['ids']:
    scenes=e.scene(sid,chain[e.levels[sid]]);result[condition][sid]={}
    for kind,key in [('corrected','corrected_full'),('a78','a78_full')]:
     p=folder/(sid+'_'+kind+'.png');pixels=(scenes[key][0].detach().cpu().clamp(0,1).permute(1,2,0).numpy()*255).round().astype('uint8');Image.fromarray(pixels).save(p)
     result[condition][sid][kind]={**measure.measure(p,sid),'texture_sha256':entry['png_sha256'],'codec_entry':entry_path,'codec_entry_sha256':sha(entry_path)}
    save(out/'prefix.json',{'rows':result,'texture_updates':0,'corrector_updates':0,'PRN_updates':0})
 e.unchanged();assert all(sha(p)==h for p,h in bindings.items())
 save(out/'metrics.json',{'status':'completed_bound_actual_coded_a78_and_shared_proxy_metrics','rows':result,'source_bindings':bindings,'PRN_unchanged':True,'corrector_unchanged':True,'test_UE_attack_residuals':False,'new_texture_or_model_updates':0,'source_sha256':sha(__file__)})
 save(out/'status.json',{'status':'completed_actual_coded_shared_complete_proxy','metrics_sha256':sha(out/'metrics.json'),'new_UE_frames':0,'model_updates':0})
try:main()
except BaseException:
 job=load(sys.argv[1]);out=Path(job['output']);out.mkdir(exist_ok=True);save(out/'status.json',{'status':'failed_stopped_no_retry','error':traceback.format_exc()});raise
