from pathlib import Path
import sys,os
b=Path('/data/zhurunze/TACO_Reproduction/experiments/ue_calibrated_20261031');sys.path.insert(0,str(b/'code'));from stage_common import *
out=b/'diagnostic_anchor_modes';out.mkdir(exist_ok=False);gpu=admit_gpu(out/'gpu_preflight.json');os.environ['CUDA_VISIBLE_DEVICES']=gpu['chosen']['uuid']
import torch,numpy as np
from PIL import Image
from proxy_engine import ProxyEngine,pixels
# Match the parent optimizer seed and numerical flags, compare two equivalent
# execution contexts, without gradients, optimization, newPNG candidates or UE.
torch.set_num_threads(4);torch.manual_seed(2026);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
e=ProxyEngine('cuda:0');anchor=load(b/'initial_calibration_sources.json')['anchors'][0];chain=e.chain(anchor['codec_entry']);sid='4386'
with Image.open(anchor['rows'][sid]['full_proxy']['png']) as im:expected=np.array(im.convert('RGB'),copy=True)
rows=[]
for name,context in [('no_grad',torch.no_grad),('inference_mode',torch.inference_mode)]:
 with context():a=pixels(e.scene(sid,chain[e.levels[sid]]))
 delta=np.abs(a.astype(np.int16)-expected.astype(np.int16));coords=np.argwhere(delta);Image.fromarray(a).save(out/(name+'.png'));rows.append({'context':name,'max_byte_error':int(delta.max()),'changed_channels':int((delta>0).sum()),'coordinates':coords[:20].tolist()})
e.unchanged();save(out/'result.json',{'status':'completed_two_execution_context_diagnostic_no_updates','physical_gpu':gpu['chosen']['physical_index'],'rows':rows,'new_UE_frames':0,'new_texture_updates':0});print(rows,flush=True)
