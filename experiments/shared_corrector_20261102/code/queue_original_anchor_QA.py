"""Read-only QA packaging after the specific249-cache worker finishes; no training."""
from pathlib import Path
import datetime,hashlib,json,time,traceback,zipfile,os
from PIL import Image,ImageDraw
B=Path('/data/zhurunze/TACO_Reproduction/experiments/shared_corrector_20261102');O=B/'original_anchor_cache_20261102_023638_UTC';Q=B/'data/original_anchor_QA_package'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
Q.mkdir(exist_ok=False)
try:
 save(Q/'status.json',{'status':'waiting_specific_original_anchor_cache','pid':os.getpid(),'worker_pid':2206158})
 while True:
  state=load(O/'status.json')
  if state['status']=='completed249_original_supervised_anchors_pending_QA':break
  assert not state['status'].startswith('failed'),state
  assert 'build_original_anchor_cache.py' in Path('/proc/2206158/cmdline').read_bytes().decode(),'Specific worker missing; do not restart'
  time.sleep(3)
 manifest=load(O/'manifest.json');rows=sorted(manifest['rows'],key=lambda r:r['sample_id']);assert len(rows)==249
 panels=[]
 for start in range(0,len(rows),8):
  batch=rows[start:start+8];sheet=Image.new('RGB',(960,200*len(batch)));bindings=[]
  for n,row in enumerate(batch):
   p=Path(row['QA_panel'])
   with Image.open(p) as im:
    assert im.size==(960,400);sheet.paste(im.crop((0,0,960,200)),(0,n*200))
   bindings.append({'sample_id':row['sample_id'],'source_panel':str(p),'source_panel_sha256':sha(p),'crop':[0,0,960,200],'geometry_iou':row['geometry_iou']})
  dest=Q/('sheet_%02d.png'%(start//8));sheet.save(dest);panels.append({'file':str(dest),'sha256':sha(dest),'source_bindings':bindings})
 result={'status':'packaged249_original_reference_gray_editable_QA_not_yet_actually_viewed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'camera_count':249,'sheets':panels,'source_manifest_sha256':sha(O/'manifest.json'),'geometry_below_point9':manifest['geometry_below_point9'],'all_actual_visual_review_complete':False,'new_UE_or_training_calls':0,'source_sha256':sha(__file__)}
 save(Q/'manifest.json',result)
 archive=B/'data/original_anchor_QA_package.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in Q.glob('sheet_*.png'):z.write(p,p.name)
  z.write(Q/'manifest.json','manifest.json')
 save(Q/'status.json',{'status':'completed_package_pending_actual_review','archive':str(archive),'archive_sha256':sha(archive),'sheets':len(panels),'cameras':249})
except BaseException:save(Q/'status.json',{'status':'failed_stopped_no_retry','error':traceback.format_exc()});raise
