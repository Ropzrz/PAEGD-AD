"""Geometry-first candidates; original RGB inspected for visibility only, no scores."""
import sys,json,math
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image
R=Path('/data/zhurunze/TACO_Reproduction');B=Path('/data/zhurunze/ue-gray-migration');sys.path.insert(0,str(R))
from dataset import TACODataset
from review_lit_gray_adaptation import load,sha

def main():
    out=R/'sampling_response_branch/response_camera_prescreen_20261029';out.mkdir(exist_ok=False)
    p=load(R/'prn_region_adapt/run_20261026_aligned/plan.json');old=load(R/'attack_view_split_20261028.json')
    final6={'1377','4010','0437','4904','3043','4161'}
    excluded=set(old['optimization_ids']+old['independent_attack_test_ids']+old['previously_inspected_monitor_only'])|final6
    plans=[]
    for path in sorted(B.glob('*/*/plan.json')):
        try:plan=load(path)
        except (ValueError,OSError):continue
        ids={str(j['sample_id']) for j in plan.get('jobs',[]) if isinstance(j,dict) and 'sample_id' in j}
        if ids:excluded|=ids;plans.append({'file':str(path),'sha256':sha(path),'ids':sorted(ids)})
    # These explicit poses and ranks are fixed before opening any candidate RGB.
    targets=[('near',750,-90,20),('middle',1500,0,25),('far',2500,90,20)]
    protocol={'status':'geometry_candidate_protocol_before_rgb_visibility_screen','source_sha256':sha(__file__),
        'original_plan_sha256':sha(R/'prn_region_adapt/run_20261026_aligned/plan.json'),
        'targets':targets,'range':'500<=distance<=3000;10<=elevation<=45; near<1000,middle<2000,far>=2000; top2by fixed geometry cost per bin',
        'selection_scope':'Original249 train views not in any prior server native plan or old attack IDs. Only original RGB visibility may be inspected before freezing response IDs; no response, PRN, detector or finite-loss evaluation.',
        'reject_rule':'Obvious foreground covering body or body clipping. Keep reason and candidate order; no response-based replacement after freeze.',
        'final6_images_must_remain_unopened':sorted(final6),'excluded_ids':sorted(excluded),'prior_plans':plans,
        'created_utc':datetime.now(timezone.utc).isoformat()}
    (out/'selection_protocol.json').write_text(json.dumps(protocol,indent=2))
    data=TACODataset(R/'MovieRenders',R/'images',ue_units_per_obj_unit=100.);candidates=[]
    for group,d,az,el in targets:
        pool=[]
        for s in data.samples:
            sid=s['sample_id'];v=s['info'];dist=float(v['camera_distance']);elev=float(v['camera_elevation']);angle=float(v['camera_azimuth'])
            g='near' if dist<1000 else ('middle' if dist<2000 else 'far')
            if sid not in p['sample_ids']['train'] or sid in excluded or g!=group or not(500<=dist<=3000 and 10<=elev<=45):continue
            cost=abs(math.log(dist/d))+abs(elev-el)/60+abs((angle-az+180)%360-180)/180
            pool.append((cost,s,dist,elev,angle))
        assert len(pool)>=2,('Not enough metadata candidates',group)
        for rank,(cost,s,dist,elev,angle) in enumerate(sorted(pool,key=lambda x:(x[0],x[1]['sample_id']))[:2],1):
            sid=s['sample_id'];assert sid not in final6
            source=s['files']['x_ref'];png=out/(sid+'_original_rgb_visibility.png')
            with Image.open(source) as im:im.convert('RGB').save(png)
            candidates.append({'sample_id':sid,'group':group,'rank':rank,'geometry_cost':cost,'distance':dist,'elevation':elev,'azimuth':angle,
                'metadata_file':str(s['json_path']),'metadata_sha256':sha(s['json_path']),'original_rgb':str(source),'original_rgb_sha256':sha(source),
                'visibility_png':str(png),'visibility_png_sha256':sha(png)})
    (out/'candidates.json').write_text(json.dumps({'status':'candidate_original_rgb_ready_for_actual_visibility_review','selection_protocol_sha256':sha(out/'selection_protocol.json'),'candidates':candidates,'new_final6_images_opened':0},indent=2))
    print(json.dumps(candidates,indent=2))

if __name__=='__main__':main()
