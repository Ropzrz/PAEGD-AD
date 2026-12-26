"""All requested images, fixed mask ROI, no visual-result based candidate selection."""
from common import *
from PIL import Image,ImageDraw
import numpy as np
def panels(folder,ids,pairs):
 folder=Path(folder);folder.mkdir(exist_ok=False);out=[]
 for offset in range(0,len(ids),3):
  chunk=ids[offset:offset+3];canvas=Image.new('RGB',(1280,1020),'white');d=ImageDraw.Draw(canvas)
  for row,sid in enumerate(chunk):
   mask=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
   with Image.open(mask) as im:a=np.array(im.convert('L'))>127
   ys,xs=np.where(a);box=(max(0,int(xs.min())-20),max(0,int(ys.min())-20),min(1920,int(xs.max())+21),min(1080,int(ys.max())+21))
   for col,(label,png) in enumerate(pairs[sid]):
    with Image.open(png) as im:
     im=im.convert('RGB');canvas.paste(im.resize((480,270)),(col*640,row*340+25));crop=im.crop(box);crop.thumbnail((155,270));canvas.paste(crop,(col*640+480,row*340+25))
    d.text((col*640+8,row*340+5),sid+' '+label,fill='black')
  p=folder/f'panel_{offset//3:02d}.png';canvas.save(p);out.append({'file':str(p),'sha256':sha(p),'ids':list(chunk),'pngs':{sid:[{'label':l,'file':str(f),'sha256':sha(f)} for l,f in pairs[sid]] for sid in chunk}})
 save(folder/'panels.json',{'status':'pending_actual_all_panel_review','panels':out,'source_sha256':sha(__file__)});return out
if __name__=='__main__':
 folder=Path(sys.argv[1]);contract=load(folder/'contract_review.json');rows={x['sample_id']:x for x in contract['rows']};ids=[sid for sid in OPT if sid in rows];pairs={sid:[('original fixed reference',next((R/'MovieRenders'/sid).glob('LS_TruckRendering.rgb.'+sid+'.*'))),('I new native',rows[sid]['png'])] for sid in ids};panels(folder/'qa',ids,pairs)
