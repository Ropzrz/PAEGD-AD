"""Create hash-checked final QA sheets before detector results are read."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())

ap=argparse.ArgumentParser()
ap.add_argument('comparison',type=Path)
ap.add_argument('output',type=Path)
args=ap.parse_args()
base,out=args.comparison.resolve(),args.output.resolve()
qp=base/'final_native/queue.json';pp=base/'final_proxy/proxy_frames.json'
q,proxy=read(qp),read(pp)
assert read(base/'final_native/worker.json')['status']=='all_192_pending_visual_QA'
assert read(base/'final_proxy/worker.json')['status']=='proxy_complete_pending_visual_QA'
assert proxy['queue_sha256']==sha(qp) and len(proxy['frames'])==288 and len(q['queue'])==192
native={}
for item in q['queue']:
    path=Path(item['plan']); assert sha(path)==item['plan_sha256']
    rp=path.parent/'production_receipt.json';r=read(rp)
    assert r['queue_sha256']==sha(qp) and r['plan_sha256']==item['plan_sha256']
    assert (r['view_id'],r['condition'],r['repeat'])==(item['view_id'],item['condition'],item['repeat'])
    assert r['texture_sha256']==q['selected_textures'][item['condition']]['png_sha256'] and sha(r['png'])==r['sha256']
    key=(r['view_id'],r['condition'],r['repeat']);assert key not in native
    native[key]={'path':r['png'],'sha256':r['sha256'],'receipt':str(rp),'receipt_sha256':sha(rp)}
proxies={}
for row in proxy['frames']:
    key=(row['model'],row['view_id'],row['condition'],row['repeat']);assert key not in proxies
    assert row['queue_sha256']==sha(qp) and sha(row['image'])==row['image_sha256']
    corresponding=native[row['view_id'],row['condition'],row['repeat']]
    assert row['native_receipt_sha256']==corresponding['receipt_sha256']
    proxies[key]={'path':row['image'],'sha256':row['image_sha256']}
ids=sorted({r['view_id'] for r in q['queue']});assert len(ids)==24 and len(native)==192 and len(proxies)==288
assert not out.exists();out.mkdir(parents=True)
manifest={'queue_sha256':sha(qp),'proxy_frames_sha256':sha(pp),'detector_results_read':0,'panels':{},'frames':{}}
for sid in ids:
    sheet=Image.new('RGB',(1920,6*300),'white');draw=ImageDraw.Draw(sheet);frame_rows=[]
    for n,(model,condition) in enumerate((('a78','BF'),('a78','I'),('a78','F_a78'),('retrained','BF'),('retrained','I'),('retrained','F_retrained'))):
        for col,(domain,rep) in enumerate((('UE',1),('UE',2),('PRN',1),('PRN',2))):
            source=native[sid,condition,rep] if domain=='UE' else proxies[model,sid,condition,rep]
            with Image.open(source['path']) as image:
                assert image.size==(1920,1080)
                sheet.paste(image.convert('RGB').resize((480,270),Image.Resampling.LANCZOS),(col*480,n*300+25))
            label=f'{sid} {model} {condition} {domain}{rep} {source["sha256"][:12]}'
            draw.text((col*480+3,n*300+5),label,fill='black')
            frame_rows.append({'model':model,'condition':condition,'domain':domain,'repeat':rep,**source})
    path=out/(sid+'.jpg');sheet.save(path,quality=95)
    manifest['panels'][sid]={'path':str(path),'sha256':sha(path)};manifest['frames'][sid]=frame_rows
with (out/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
