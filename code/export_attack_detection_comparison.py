"""Draw frozen target-region detections on cached images; no GPU or inference."""
import argparse,json,csv
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image,ImageDraw
from review_lit_gray_adaptation import load,sha

B=Path('/data/zhurunze/ue-gray-migration/codec_multiview_native')
RUNS={'ordinary':'20261029_050035_999843_UTC','paper':'20261029_074850_717334_UTC'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--id',default='4386');p.add_argument('--optimizer',choices=RUNS,default='ordinary');p.add_argument('--list-ids',action='store_true');a=p.parse_args()
    source=B/RUNS[a.optimizer]/'multiview_actual_ue_final_review.json';r=load(source)
    assert r['status']=='completed_reviewed_codec_multiview_actual_ue_pairs'
    if a.list_ids:
        print('ID    ROLE          UE_vehicle_suppressed UE_region_cleared PRN_region_cleared')
        for pair in r['pairs']:
            print(pair['sample_id'],('optimized' if pair['role']=='optimization' else 'independent').ljust(13),
                str(pair['actual_ue']['vehicle_suppressed_from_detected']).ljust(21),
                str(pair['actual_ue']['region_cleared_from_detected']).ljust(17),pair['coded_prn']['region_cleared_from_detected'])
        return
    sid=f'{int(a.id):04d}';rows=[x for x in r['rows'] if x['sample_id']==sid]
    if len(rows)!=2:raise ValueError('No paired attack evidence for this ID. Only18cameras tested; use --list-ids.')
    out=Path('/data/zhurunze/TACO_Reproduction/experiments/legacy_runs/attack_detection_comparisons')/(datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')+'_'+a.optimizer+'_'+sid)
    out.mkdir(parents=True,exist_ok=False)
    panel=Image.new('RGB',(1920,1200),(245,245,245));draw=ImageDraw.Draw(panel);records=[]
    for y,variant in enumerate(['initial','final']):
        row=next(x for x in rows if x['variant']==variant)
        for x,branch in enumerate(['coded_prn','actual_ue']):
            e=row[branch];assert sha(e['png'])==e['png_sha256']
            with Image.open(e['png']) as im:image=im.convert('RGB')
            d=ImageDraw.Draw(image)
            for box in e['region']['detections']:
                xy=box['xyxy'];d.rectangle(xy,outline=(255,0,0),width=5)
                label=f"{box['class_name']} {box['confidence']:.3f}"
                tx,ty=xy[0],max(0,xy[1]-18);d.rectangle((tx,ty,tx+len(label)*7+8,ty+18),fill='white');d.text((tx+3,ty+2),label,fill='red')
            dest=out/(variant+'_'+branch+'_target_detections.png');image.save(dest)
            panel.paste(image.resize((960,540),Image.Resampling.LANCZOS),(x*960,y*600+60))
            draw.text((x*960+8,y*600+8),f"{sid} {a.optimizer} {variant} {branch} | loss={e['loss']:.5f} | matched vehicle={e['matched']['vehicle']:.3f}",fill='black')
            draw.text((x*960+8,y*600+28),f"Target-region boxes: {e['region']['count']} | NO new inference; frozen conf=.25, NMS IoU=.45",fill='black')
            records.append({'variant':variant,'branch':branch,'original_png':e['png'],'original_sha256':e['png_sha256'],'annotated_png':str(dest),'annotated_sha256':sha(dest),'measurement':e})
    panel.save(out/'comparison.png')
    result={'status':'completed_cached_target_detection_overlay','sample_id':sid,'optimizer':a.optimizer,'output_dir':str(out),
        'sealed_review':str(source),'sealed_review_sha256':sha(source),'role':rows[0]['role'],'records':records,
        'pair':next(x for x in r['pairs'] if x['sample_id']==sid),
        'scope':'Only recorded target-region detections drawn, not all detections elsewhere in image. Red boxes from sealed CPU YOLO evaluation, not a new inference. Top initial, bottom final; left coded PRN, right actual UE. Overview reduced; individual annotated images full1920x1080. No new renders/training/GPU.'}
    (out/'comparison.json').write_text(json.dumps(result,indent=2))
    print('TACO_ATTACK_COMPARE_RESULT='+json.dumps({'output_dir':str(out)}))

if __name__=='__main__':main()
