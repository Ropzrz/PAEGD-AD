from pathlib import Path
import datetime,hashlib,json
R=Path(__file__).resolve().parents[3];B=R/'experiments/shared_corrector_20261102';root=B/'data/cache_QA'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
previous=B/'data/actual_QA_prefix9.json';receipt=json.loads(previous.read_text());rows=receipt['panels'][:]
manifest=json.loads((root/'manifest.json').read_text())
for sid in ['0938','1162','1272','1347']:
 p=root/'qa'/(sid+'.png')
 rows.append({'sample_id':sid,'local_panel':str(p),'panel_sha256':sha(p),'server_panel':manifest['cameras'][sid]['QA_panel'],'actual_viewed':True,
 'finding':'Severe existing tree occlusion not represented in geometric editable mask; quarantine from fitting pending final quality manifest, not detection-based exclusion.' if sid=='1162' else 'Corresponding framing and editable mask; existing texture/appearance error retained. 0938 is a close cropped view, retained for review without efficacy filtering.'})
policy=B/'docs/TECHNICAL_QA_POLICY.md'
result={'status':'actual_visual_prefix13_with_technical_occlusion_quarantine','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'actual_reviewed_count':13,'total_panels':41,'all_actual_visual_review_complete':False,
 'previous_receipt_sha256':sha(previous),'cache_manifest_sha256':sha(root/'manifest.json'),
 'training_pre_QA_policy':str(policy),'training_pre_QA_policy_sha256':sha(policy),
 'technical_quarantine_ids':['1162'],'quarantine_applies_to_original_training_anchor_too':True,
 'model_results_used_for_policy':False,'panels':rows}
p=B/'data/actual_QA_prefix13.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(sha(p))
