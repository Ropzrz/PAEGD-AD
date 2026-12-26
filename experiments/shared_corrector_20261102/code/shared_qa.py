"""Full-frame plus target-ROI panels; explicit source identity, no auto approval."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw
R=Path('/data/zhurunze/TACO_Reproduction');B=R/'experiments/shared_corrector_20261102'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
def final_input_gate(sid):
    if sid in load(B/'new_test_ids_freeze.json')['ids']:
        s=load(B/'selected_texture_freeze.json');assert s['method_and_corrector_frozen'] and s['optimization_steps_completed']==2560
        assert sha(s['png'])==s['png_sha256'] and sha(s['corrector_selection'])==s['corrector_selection_sha256']
def panels(folder,ids,pairs):
    folder=Path(folder);folder.mkdir(exist_ok=False);output=[]
    new={r['sample_id']:r for r in load(B/'new_test_ids_freeze.json')['rows']}
    for offset in range(0,len(ids),3):
        chunk=ids[offset:offset+3];canvas=Image.new('RGB',(1280,1020),'white');draw=ImageDraw.Draw(canvas)
        for row,sid in enumerate(chunk):
            final_input_gate(sid);assert len(pairs[sid])==2;mask=next((R/'MovieRenders'/sid).glob('LS_TruckRendering.Mask.'+sid+'.*'))
            if sid in new:assert sha(mask)==new[sid]['mask_sha256']
            with Image.open(mask) as im:ys,xs=np.where(np.array(im.convert('L'))>127)
            assert len(xs);box=(max(0,int(xs.min())-20),max(0,int(ys.min())-20),min(1920,int(xs.max())+21),min(1080,int(ys.max())+21))
            for col,(label,file) in enumerate(pairs[sid]):
                with Image.open(file) as im:
                    im=im.convert('RGB');assert im.size==(1920,1080);canvas.paste(im.resize((480,270)),(col*640,row*340+25));crop=im.crop(box);crop.thumbnail((155,270));canvas.paste(crop,(col*640+480,row*340+25))
                draw.text((col*640+8,row*340+5),sid+' '+label,fill='black')
        file=folder/('panel_%02d.png'%(offset//3));canvas.save(file);output.append({'panel':str(file),'sha256':sha(file),'ids':chunk,'source_images':{sid:[{'label':label,'png':str(p),'sha256':sha(p)} for label,p in pairs[sid]] for sid in chunk}})
    (folder/'panels.json').write_text(json.dumps({'status':'pending_actual_visual_review','panels':output,'actual_visual_review_complete':False,'source_sha256':sha(__file__)},indent=2)+'\n');return output

def test_geometry_panels(folder,context_file,ids):
    """Show actual post-freeze depth, target/geometry alignment and editable parts."""
    import torch
    import torch.nn.functional as F
    folder=Path(folder);folder.mkdir(exist_ok=False);context=load(context_file);pairs={}
    for sid in ids:
        final_input_gate(sid);row=context['rows'][sid]
        assert sha(row['camera_cache'])==row['camera_cache_sha256'] and sha(row['geometry'])==row['geometry_sha256']
        static=torch.load(row['camera_cache'],map_location='cpu',weights_only=True)
        geometry=torch.load(row['geometry'],map_location='cpu',weights_only=True)
        with Image.open(row['inputs']['reference']['path']) as im:ref=np.array(im.convert('RGB'),copy=True)
        with Image.open(row['inputs']['target_mask']['path']) as im:target=np.array(im.convert('L'))>127
        alpha=geometry['alpha'].squeeze().numpy()>.5;editable=geometry['region'].squeeze().numpy().astype(bool)
        overlay=ref.astype(np.float32)*.4
        overlay[target]+=np.array([100,0,0]);overlay[alpha]+=np.array([0,100,0]);overlay[editable]+=np.array([0,0,100])
        overfile=folder/(sid+'_geometry.png');Image.fromarray(overlay.clip(0,255).astype('uint8')).save(overfile)
        depth=F.interpolate(static['depth'][:,:1,140:500],size=(1080,1920),mode='bilinear',align_corners=False)[0,0].numpy()
        assert np.isfinite(depth).all();lo,hi=np.quantile(depth[target],[.02,.98]);assert hi>lo
        d=((depth-lo)/(hi-lo)).clip(0,1);rgb=np.stack((d,1-np.abs(d-.5)*2,1-d),-1);rgb[~target]*=.2
        depthfile=folder/(sid+'_depth.png');Image.fromarray((rgb*255).round().astype('uint8')).save(depthfile)
        pairs[sid]=[('R target G geometry B editable',str(overfile)),('depth 2-98% target display only',str(depthfile))]
    return panels(folder/'panels',ids,pairs)
