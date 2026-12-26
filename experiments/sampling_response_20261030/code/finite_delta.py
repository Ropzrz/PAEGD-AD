"""One-shot finite gradient directions with frozen quantized dose; no search by loss."""
import hashlib
import numpy as np
from PIL import Image

def finite_pair(anchor,gradient,target=8/255,maximum=32/255):
    anchor=np.asarray(anchor,dtype=np.float64);gradient=np.asarray(gradient,dtype=np.float64)
    if anchor.shape!=(512,512,3) or gradient.shape!=anchor.shape:raise ValueError('Expected RGB512 arrays')
    if not np.isfinite(anchor).all() or not np.isfinite(gradient).all():raise ValueError('Nonfinite anchor/gradient')
    if anchor.min()<0 or anchor.max()>1 or np.max(np.abs(anchor*255-np.rint(anchor*255)))>1e-7:raise ValueError('Anchor must be original 8-bit PNG values')
    sigma=float(np.sqrt(np.mean(gradient**2)))
    if sigma<=1e-20:raise ValueError('Zero gradient; stop without new direction search')
    direction=np.clip(gradient/sigma,-4,4)
    def quant(scale,sign):
        delta=np.clip(sign*scale*direction,-maximum,maximum)
        return np.rint(np.clip(anchor+delta,0,1)*255)/255
    result={}
    for name,sign in [('descent',-1),('ascent',1)]:
        def rms(x):return float(np.sqrt(np.mean((x-anchor)**2)))
        lo,hi=0.,target
        while rms(quant(hi,sign))<target:
            hi*=2
            if hi>1e6:raise ValueError(f'{name} dose unattainable within frozen bounds; stop')
        for _ in range(48):
            mid=(lo+hi)/2
            if rms(quant(mid,sign))<target:lo=mid
            else:hi=mid
        scale,x=min([(k,quant(k,sign)) for k in [lo,hi]],key=lambda k:abs(rms(k[1])-target))
        actual=rms(x);mx=float(np.max(np.abs(x-anchor)))
        if abs(actual-target)/target>.01 or mx>maximum+1e-12:raise ValueError('Quantized dose contract failed; stop')
        result[name]={'array':np.rint(x*255).astype(np.uint8),'scale':scale,'quantized_delta_rms':actual,'quantized_max_abs_delta':mx,
            'clipped_direction_fraction':float(np.mean(np.abs(gradient/sigma)>4)),
            'description':'Single anchor gradient; fixed component clipping, dose scaling and 8-bit quantization only; no loss-based direction or dose search.'}
    return result

def write_pair(folder,anchor_png,gradient):
    from pathlib import Path
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    with Image.open(anchor_png) as im:anchor=np.array(im.convert('RGB'),dtype=np.float64)/255
    result=finite_pair(anchor,gradient)
    for key,item in result.items():
        arr=item.pop('array');path=folder/(key+'.png');Image.fromarray(arr).save(path)
        item.update(png=str(path),png_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result
