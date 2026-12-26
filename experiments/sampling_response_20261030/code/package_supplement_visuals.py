"""Copy actual/predicted pixels into labeled review panels; no scene modification."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path('/data/zhurunze/TACO_Reproduction');S=R/'sampling_response_branch';sys.path.insert(0,str(R))
from review_lit_gray_adaptation import load,sha
def main():
    f=Path((R/'sampling_supplement_stage2_latest.txt').read_text().strip());native=f/'native';state=load(native/'status.json');pred=load(f/'combined_predictions.json')
    reviewfile=native/'finite_response_evaluation/review.json';review=load(reviewfile)
    assert state['status']=='completed_awaiting_quality_and_memory_review' and len(state['results'])==16
    assert review['status']=='completed_finite_response_measurements_pending_actual_visual_and_provenance' and len(review['rows'])==40
    out=native/'visual_review_package';out.mkdir(exist_ok=False)
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    except OSError:font=ImageFont.load_default()
    index={'status':'completed_visual_packaging_not_manual_acceptance','source_sha256':sha(__file__),'plan_sha256':sha(native/'plan.json'),'measurement_review_sha256':sha(reviewfile),'panels':[],'originals':[],
        'actual_visual_review_passed':False,'attack_expansion_gate_accepted':False,'final6_images_read':0,
        'scope':'Full scene overview explicitly resized480x270. ROI panels copy original pixels exactly, though a viewer may resize them. Original1920x1080 PNGs remain authoritative. Creating panels does not inspect them or certify quality.'}
    seen=set()
    for sid in ['0007','3365','2128','1636']:
        sample=next(x for x in pred['rows'] if x['sample_id']==sid);mask=np.load(sample['editable_mask']).astype(bool);yy,xx=np.where(mask);assert len(xx)
        box=(max(0,int(xx.min())-32),max(0,int(yy.min())-32),min(1920,int(xx.max())+33),min(1080,int(yy.max())+33))
        for method in ['baseline_mip0','corrected']:
            items=[]
            for v in ['anchor','descent','ascent','anchor_repeat']:
                a=state['results'][sid+'_'+v];items.append(('UE '+v,Path(a['png']),a['sha256']))
            for v in ['anchor','descent','ascent']:
                a=next(x for x in pred['rows'] if x['sample_id']==sid and x['method']==method and x['variant']==v);items.append((method+' '+v,Path(a['scene_png']),a['scene_sha256']))
            cw,ch=box[2]-box[0],box[3]-box[1];roi=Image.new('RGB',(cw*4,(ch+28)*2+32),(30,30,30));overview=Image.new('RGB',(480*4,(270+28)*2+32),(30,30,30))
            ImageDraw.Draw(roi).text((8,5),sid+' '+method+' | original pixels ROI',font=font,fill='white');ImageDraw.Draw(overview).text((8,5),sid+' '+method+' | resized full scenes480x270',font=font,fill='white')
            records=[]
            for i,(label,path,h) in enumerate(items):
                assert sha(path)==h
                with Image.open(path) as im:im=im.convert('RGB');assert im.size==(1920,1080);cropped=im.crop(box);small=im.resize((480,270),Image.Resampling.LANCZOS)
                x=(i%4)*cw;y=32+(i//4)*(ch+28);roi.paste(cropped,(x,y+28));ImageDraw.Draw(roi).text((x+3,y+3),label,font=font,fill='white')
                assert np.array_equal(np.array(cropped),np.array(roi.crop((x,y+28,x+cw,y+28+ch))))
                x=(i%4)*480;y=32+(i//4)*298;overview.paste(small,(x,y+28));ImageDraw.Draw(overview).text((x+3,y+3),label,font=font,fill='white')
                records.append({'label':label,'original_png':str(path),'original_sha256':h})
                if str(path) not in seen:index['originals'].append({'png':str(path),'sha256':h});seen.add(str(path))
            for kind,panel in [('roi',roi),('overview',overview)]:
                p=out/(sid+'_'+method+'_'+kind+'.png');panel.save(p)
                index['panels'].append({'sample_id':sid,'method':method,'kind':kind,'panel':str(p),'panel_sha256':sha(p),'roi_box':box,'originals':records,'pixel_copy_verified':kind=='roi','visually_reviewed':False})
    assert len(index['originals'])==40 and len(index['panels'])==16
    (out/'index.json').write_text(json.dumps(index,indent=2));print(out/'index.json')
if __name__=='__main__':main()
