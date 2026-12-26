"""Freeze prospective protocol and detach exactly12 initial native images."""
from common import *
import subprocess,os
from datetime import datetime,timezone
from native import prepare

def main():
 assert not (B/'protocol_freeze.json').exists() and not (B/'baseline_launch.json').exists()
 original=load(B/'frozen/original_attack_view_split_20261028.json');assert original['optimization_ids']==list(OPT) and not set(OPT)&set(FINAL)
 baseline=Path(load(PRE/'baseline_launch.json')['output']);initial=PRE/'frozen/global_reference.png';assert sha(initial)==CFG['initial_sha256'];assert sha(PRN)==PRN_SHA
 import shutil
 shutil.copyfile(initial,B/'frozen/initial.png');bindings={str(p):sha(p) for p in [B/'config.json',B/'docs/PROTOCOL.md',B/'frozen/original_attack_view_split_20261028.json',B/'frozen/initial.png',B/'code/common.py',B/'code/native.py',B/'code/start_baseline.py',B/'code/run_baseline.py',B/'code/metrics.py',R/'code/ue_codec_client.py',R/'code/ue_codec_online_editor.py',PRE/'code/two_factor_methods.py',PRE/'code/frozen_context.py',PRN,R/'yolov8x.pt',GRAY,SOURCE_PLAN,R/'Truck/Truck.obj',R/'material_alignment/verified_mapping.json']};save(B/'protocol_freeze.json',{'status':'full_budget_protocol_frozen_before12_initial_UE','created_utc':datetime.now(timezone.utc).isoformat(),'bindings':bindings,'new_UE_images':0,'final6_images_read':0,'optimization_steps':0,'UE_budget':CFG['UE_budget'],'selected_checkpoint_reading_UE_forbidden':True})
 out=B/('baseline_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC'));prepare(out,[(sid,'I_r1',B/'frozen/initial.png') for sid in OPT],'Fixed initial12 before optimization; only residency determines frozen sampling levels; no candidate comparison')
 with (out/'coordinator.log').open('x') as log:p=subprocess.Popen([PY,'-u',str(B/'code/run_baseline.py'),str(out)],cwd=B,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 save(B/'baseline_launch.json',{'pid':p.pid,'output':str(out),'protocol_freeze_sha256':sha(B/'protocol_freeze.json'),'plan_sha256':sha(out/'plan.json'),'detached':True});print('Detached baseline coordinator',p.pid,out)
if __name__=='__main__':main()
