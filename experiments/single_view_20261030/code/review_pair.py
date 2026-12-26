"""Frozen-profile provenance, actual draw pose/residency, and full-view QA panels."""
from pathlib import Path
import sys,json
R=Path('/data/zhurunze/TACO_Reproduction');sys.path.insert(0,str(R/'code'))
from feedback_common import B,LEVELS,sha,load,save
from PIL import Image,ImageDraw
import numpy as np
PAIR=('2128','1636')
OLD=R/'experiments/sampling_response_20261030/evidence/supplement_stage2/20261030_051454_UTC/native'
def production(path):
 rows=[json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
 rows=[x for x in rows if x['unscaled_view_width']==1920 and x['unscaled_view_height']==1080 and not x['scene_capture']]
 assert len(rows)>=10
 return rows[-10:]
def inspect(folder,reference=None):
 folder=Path(folder);plan=load(folder/'plan.json');state=load(folder/'status.json')
 assert state['status']=='completed_awaiting_quality_and_memory_review' and state['plan_sha256']==sha(folder/'plan.json')
 assert plan['profile_sha256']=='b2ab15ee2ef7a5af29c9d072188e4e1abb81dbe7643d319dcd49be0c3387cc10'
 rows=[]
 for job in plan['jobs']:
  sid=job['sample_id'];assert sid in PAIR
  label=job['label'];binding=load(folder/(label+'_texture_binding.json'));post=load(folder/(label+'_post_draw.json'));trace=production(folder/(label+'_draw_trace.jsonl'));old=production(OLD/(sid+'_anchor_draw_trace.jsonl'))
  assert binding['png_sha256']==job['texture_replay']['png_sha256']==sha(job['texture_replay']['png'])
  assert binding['srgb'] and binding['address']=='repeat' and not binding['assets_saved'] and {x['slot'] for x in binding['bindings']}=={0,3}
  assert post['success'] and not post['assets_saved'] and post['rhi_format']=='PF_DXT1' and post['rhi_srgb_flag'] and post['rhi_width']==post['rhi_height']==512//2**LEVELS[sid]
  pose={k:old[-1][k] for k in ('origin_x','origin_y','origin_z')}
  for t in trace:
   assert t['rhi_width']==t['rhi_height']==512//2**LEVELS[sid]
   assert abs(t['view_material_texture_mip_bias']+.3)<1e-6
   assert all(abs(t[k]-v)<1e-3 for k,v in pose.items()),(sid,pose,t)
  result=state['results'][label];assert sha(result['png'])==result['sha256']
  with Image.open(result['png']) as im:assert im.size==(1920,1080);im.verify()
  rows.append({'label':label,'sample_id':sid,'png':result['png'],'png_sha256':result['sha256'],'binding_sha256':sha(folder/(label+'_texture_binding.json')),'post_sha256':sha(folder/(label+'_post_draw.json')),'trace_sha256':sha(folder/(label+'_draw_trace.jsonl')),'observed_last10_rhi_width':512//2**LEVELS[sid],'camera_position':pose})
 # Panels show all cameras, entire scene plus a mask-defined ROI; no candidate selection.
 canvas=Image.new('RGB',(1280,1280),'white');draw=ImageDraw.Draw(canvas)
 refstate=load(Path(reference)/'status.json') if reference else state
 for k,sid in enumerate(PAIR):
  top=next(x for x in refstate['results'].values() if x['sample_id']==sid)
  choices=[x for x in rows if x['sample_id']==sid];bottom=choices[-1]
  p=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
  with Image.open(p) as im:a=np.array(im.convert('L'))>127
  ys,xs=np.where(a);box=(max(0,int(xs.min())-20),max(0,int(ys.min())-20),min(1920,int(xs.max())+21),min(1080,int(ys.max())+21))
  for row,png in enumerate([top['png'],bottom['png']]):
   with Image.open(png) as im:
    im=im.convert('RGB');canvas.paste(im.resize((640,360)),(k*640,row*390+28))
    roi=im.crop(box);roi.thumbnail((640,220));canvas.paste(roi,(k*640,800+row*240+24))
   draw.text((k*640+8,row*390+5),sid+(' frozen U0 reference' if row==0 else ' current/repeat'),fill='black')
   draw.text((k*640+8,800+row*240+4),'Mask ROI '+('baseline' if row==0 else 'current'),fill='black')
 panel=folder/'qa_all_development.png';canvas.save(panel)
 report={'status':'passed_automated_pose_residency_and_binding_checks_pending_visual','source_sha256':sha(__file__),'plan_sha256':sha(folder/'plan.json'),'rows':rows,'panel':str(panel),'panel_sha256':sha(panel),'manual_visual_review_required':True}
 save(folder/'contract_review.json',report);return report
if __name__=='__main__':print(json.dumps(inspect(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None),indent=2))
