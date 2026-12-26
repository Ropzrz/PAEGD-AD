"""Seal the41 panels actually viewed, with one explicit technical quarantine."""
from pathlib import Path
import collections,datetime,hashlib,json
R=Path(__file__).resolve().parents[3];B=R/'experiments/shared_corrector_20261102';root=B/'data/cache_QA'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
previous=B/'data/actual_QA_prefix13.json';old=json.loads(previous.read_text());rows=old['panels'][:]
manifest=json.loads((root/'manifest.json').read_text())
new_ids=['1397','1497','1541','1636','1532','1659','1822','1988','2074','2077','2128','2616','2739','3333','3365','3589','3605','3635','3776','3904','4221','4354','4566','4735','4786','4836','4857','4957']
for sid in new_ids:
 p=root/'qa'/(sid+'.png');assert p.is_file()
 rows.append({'sample_id':sid,'local_panel':str(p),'panel_sha256':sha(p),'server_panel':manifest['cameras'][sid]['QA_panel'],'actual_viewed':True,'finding':'Corresponding framing/editable region; visible proxy appearance differences retained, no major unmodeled foreground occluder observed.'})
assert len(rows)==len({r['sample_id'] for r in rows})==len(manifest['cameras'])==41
review=json.loads((B/'data/source_review_and_split.json').read_text());groups={k:[r for r in v if r['sample_id']!='1162'] for k,v in review['groups'].items()}
def counts(rs):return {'observations':len(rs),'camera_texture_pairs':len({(r['sample_id'],r['texture_sha256']) for r in rs}),'cameras':len({r['sample_id'] for r in rs}),'textures':len({r['texture_sha256'] for r in rs})}
mult=collections.defaultdict(set)
for r in groups['fit']:mult[r['sample_id']].add(r['texture_sha256'])
policy=B/'docs/TECHNICAL_QA_POLICY.md'
result={'status':'completed_actual_visual_review_all41_with_explicit_training_quarantine','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'actual_reviewed_count':41,'all_actual_visual_review_complete':True,'all_views_unoccluded':False,
 'previous_receipt_sha256':sha(previous),'cache_manifest_sha256':sha(root/'manifest.json'),
 'technical_policy_sha256':sha(policy),'panels':rows,'technical_quarantine_ids':['1162'],
 'quarantine_applies_to_original_training_anchor_too':True,'detector_scores_used_for_exclusion':False,
 'quality_admissible_source_groups':{k:counts(v) for k,v in groups.items()},
 'single_texture_fit_camera_ids':[k for k,v in mult.items() if len(v)==1],
 'multi_texture_response_fit_camera_ids':[k for k,v in mult.items() if len(v)>=2],
 'original249_anchor_QA_complete':False,'training_started':False}
p=B/'data/actual_QA_complete41.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['actual_reviewed_count','quality_admissible_source_groups','single_texture_fit_camera_ids']}))
