"""Actual reference/gray and geometry/depth diagnostic panels; never approves QA."""
from pathlib import Path
import datetime,hashlib,json
import numpy as np
from PIL import Image,ImageDraw
import torch
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/prn_ue_loop_20261103'
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def panels(folder,ids,pairs):
 folder=Path(folder);folder.mkdir(exist_ok=False);result=[]
 for offset in range(0,len(ids),3):
  chunk=ids[offset:offset+3];canvas=Image.new('RGB',(1280,1020),'white');draw=ImageDraw.Draw(canvas)
  for row,sid in enumerate(chunk):
   maskpath=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
   with Image.open(maskpath) as im:ys,xs=np.where(np.array(im.convert('L'))>127)
   assert len(xs);box=(max(0,int(xs.min())-20),max(0,int(ys.min())-20),min(1920,int(xs.max())+21),min(1080,int(ys.max())+21))
   for col,(label,file) in enumerate(pairs[sid]):
    with Image.open(file) as im:
     im=im.convert('RGB');assert im.size==(1920,1080);canvas.paste(im.resize((480,270)),(col*640,row*340+25));crop=im.crop(box);crop.thumbnail((155,270));canvas.paste(crop,(col*640+480,row*340+25))
    draw.text((col*640+8,row*340+5),sid+' '+label,fill='black')
  path=folder/('panel_%02d.png'%(offset//3));canvas.save(path);result.append({'panel':str(path),'sha256':sha(path),'ids':chunk,'source_images':{s:[{'label':label,'png':str(p),'sha256':sha(p)} for label,p in pairs[s]] for s in chunk}})
 with (folder/'panels.json').open('x') as f:f.write(json.dumps({'panels':result,'actual_visual_review_complete':False},indent=2)+'\n')
 return result
def main():
 context=load(B/'pool_context_manifest.json');ids=[s for s in context['pool_ids'] if s in context['rows']];O=B/'data/pool_QA_panels';O.mkdir(exist_ok=False);compare={};diagnostic={};notes={}
 for sid in ids:
  r=context['rows'][sid];assert sha(r['geometry'])==r['geometry_sha256'];geo=torch.load(r['geometry'],map_location='cpu',weights_only=True)
  refpath=r['inputs']['reference']['path'];graypath=r['inputs']['gray']['path'];compare[sid]=[('original reference',refpath),('actual neutral UE',graypath)]
  with Image.open(refpath) as im:ref=np.array(im.convert('RGB'),copy=True)
  with Image.open(r['inputs']['target_mask']['path']) as im:target=np.array(im.convert('L'))>127
  with Image.open(r['inputs']['depth']['path']) as im:depth=np.array(im.convert('L'),copy=True)
  alpha=geo['alpha'].squeeze().numpy()>.5;editable=geo['region'].squeeze().numpy()>.5
  overlay=ref.astype(np.float32)*.4;overlay[target]+=[100,0,0];overlay[alpha]+=[0,100,0];overlay[editable]+=[0,0,100]
  gf=O/(sid+'_geometry.png');Image.fromarray(overlay.clip(0,255).astype('uint8')).save(gf)
  display=np.repeat(depth[...,None],3,axis=-1);foreground=(depth<150)&editable;display[foreground]=np.array([255,0,255],dtype='uint8');df=O/(sid+'_depth_diagnostic.png');Image.fromarray(display).save(df)
  diagnostic[sid]=[('R mask G geometry B editable',str(gf)),('depth; magenta <150 edit NOT truth',str(df))]
  notes[sid]={'geometry_iou':r['geometry_iou'],'numeric_geometry_gate_passed':r['numeric_geometry_gate_passed'],'foreground_diagnostic':r['depth_foreground_diagnostic'],'actual_reference_gray_foreground_review_required':True}
 sheets=panels(O/'reference_gray',ids,compare)+panels(O/'geometry_depth',ids,diagnostic)
 with (B/'data/pool_QA_manifest.json').open('x') as f:f.write(json.dumps({'status':'pending_actual_pool24_technical_review_no_detection_reads','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'panels':sheets,'notes':notes,'actual_visual_review_complete':False,'context_manifest_sha256':sha(B/'pool_context_manifest.json'),'source_sha256':sha(__file__)},indent=2)+'\n')
 print(json.dumps({'panels':len(sheets),'views':len(ids),'actual_QA_complete':False}))
if __name__=='__main__':main()
