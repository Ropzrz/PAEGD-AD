"""Actual UE codec forward plus explicitly optional identity straight-through surrogate."""
import io,json,time,hashlib,struct
from pathlib import Path
import numpy as np
from PIL import Image
import torch

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def decode_bc1(payload,w,h):
    header=[124,0x81007,h,w,len(payload),0,1]+[0]*11+[32,4,int.from_bytes(b'DXT1','little'),0,0,0,0,0]+[0x1000,0,0,0,0]
    with Image.open(io.BytesIO(b'DDS '+struct.pack('<31I',*header)+payload)) as im:a=np.array(im.convert('RGB'),copy=True)
    return torch.from_numpy(a).permute(2,0,1)[None].float()/255

class UECodecClient:
    def __init__(self,session,timeout=600):self.session=Path(session);self.timeout=timeout;self.next_id=0;self.last_response=None
    def encode_png(self,path):
        path=Path(path).resolve();number=self.next_id;self.next_id+=1
        request={'png':str(path),'png_sha256':sha(path),'request_id':number}
        dest=self.session/'requests'/f'{number:06d}.json';assert not dest.exists()
        temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(request,indent=2));temp.replace(dest)
        result=self.session/'responses'/f'{number:06d}.json';started=time.monotonic()
        while not result.exists():
            if time.monotonic()-started>self.timeout:raise TimeoutError('Codec request timed out; do not restart render/worker automatically')
            time.sleep(.05)
        row=json.loads(result.read_text());assert row['status']=='encoded_actual_ue_platform_mips' and row['png_sha256']==request['png_sha256'] and row['request_sha256']==sha(dest)
        top=row['metadata']['mips'][0];assert sha(top['file'])==row['top_mip_sha256']
        self.last_response=row
        return decode_bc1(Path(top['file']).read_bytes(),top['width'],top['height'])
    def forward(self,texture,*,straight_through=False):
        if texture.shape!=(1,3,512,512) or not torch.isfinite(texture).all() or texture.detach().min()<0 or texture.detach().max()>1:raise ValueError('Expected finite RGB512 texture in [0,1]')
        file=self.session/'client_pngs'/f'{self.next_id:06d}.png'
        a=(texture.detach().cpu()[0].permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8);Image.fromarray(a).save(file)
        coded=self.encode_png(file).to(device=texture.device,dtype=texture.dtype)
        if straight_through:
            # Surrogate Jacobian=identity, not the derivative of quantization/BC1.
            return coded+(texture-texture.detach())
        return coded
