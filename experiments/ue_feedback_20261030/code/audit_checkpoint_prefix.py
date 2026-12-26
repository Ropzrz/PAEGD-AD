"""Audit completed checkpoints without claiming the running experiment complete."""
from pathlib import Path
import sys
from datetime import datetime,timezone
from feedback_common import B,CAMERAS,load,sha,save
from feedback_gates import acceptance
from audit_development import worker_block,visual
RUN=Path(sys.argv[1]);K=int(sys.argv[2])
def main():
 manifest=load(RUN/'run_manifest.json');state=load(RUN/'status.json');assert len(state['checkpoints'])>=K
 for p,h in manifest['source_bindings'].items():assert sha(p)==h
 baseline=Path(manifest['baseline']);base=load(baseline/'official_evaluation.json');cal=base['calibration'];E=base['E'];A={x['sample_id']:x['B'] for x in cal};accepted=B/'initial.png';control=accepted;frames=visual(baseline);rows=[]
 for i in range(1,K+1):
  p=RUN/f'checkpoint_{i:02d}';candidate=worker_block(p/'feedback',accepted,B/'initial.png');control=worker_block(p/'control',control,B/'initial.png');frames+=visual(p/'native')
  actual=load(p/'native/official_evaluation.json');d=load(p/'decision.json');expected=acceptance(cal,E,A,actual['rows'])
  assert d['accepted']==expected['accepted'] and d['rows']==expected['rows'] and d['mean_real_gain_vs_current']==expected['mean_real_gain_vs_current'] and not d['proxy_scores_used_for_acceptance']
  assert d['base_sha256']==sha(accepted) and d['texture_sha256']==sha(candidate) and all(x['texture_sha256']==sha(candidate) for x in actual['rows'])
  rows.append({'checkpoint':i,'accepted':d['accepted'],'mean_real_gain':d['mean_real_gain_vs_current'],'fixed_E':E,'decision_sha256':sha(p/'decision.json'),'candidate_sha256':sha(candidate)})
  if d['accepted']:accepted=candidate;A={x['sample_id']:x['loss'] for x in actual['rows']}
 report={'status':'passed_completed_checkpoint_prefix_audit','scope':'Only the completed prefix, not completion of the ongoing whole goal','completed_checkpoints_checked':K,'feedback_and_control_gradient_steps_checked_each':4*K,'real_UE_frames_checked':frames,'all_method_source_hashes_unchanged':True,'gradient_to_PNG_arithmetic_replayed':True,'all_visual_and_PNG_bindings_checked':True,'real_UE_decisions_independently_recomputed':True,'decisions':rows,'selected_png_after_prefix':str(accepted),'selected_sha256_after_prefix':sha(accepted),'run_manifest_sha256':sha(RUN/'run_manifest.json'),'source_sha256':sha(__file__),'full_goal_complete':False,'verified_utc':datetime.now(timezone.utc).isoformat()}
 out=RUN/f'interim_requirement_audit_through_{K:02d}.json';assert not out.exists();save(out,report);print(out);print(report)
if __name__=='__main__':main()
