"""Frozen first-pass selection and strict per-view repeated strong-detection gates."""
CAMERAS=('3365','2128','1636');MODIFIERS=('B','C','D')
def mean(x):return sum(x)/len(x)
def degradation(calibration,baseline_A,modifier):
 c={x['sample_id']:x for x in calibration};a={x['sample_id']:x for x in baseline_A};m={x['sample_id']:x for x in modifier};rows=[]
 for sid in CAMERAS:
  x,y,z=c[sid],a[sid],m[sid];flags={}
  for metric,center,margin in [('loss','B','eL'),('max_vehicle_candidate','V','eV'),('max_all_candidate','S','eS')]:
   flags[metric+'_vs_A']=z[metric]-y[metric]<=x[margin];flags[metric+'_vs_initial']=z[metric]-x[center]<=x[margin]
  flags['no_new_vehicle_from_initial_absence']=x['initial_any_vehicle_detected'] or z['matched']['vehicle']==0
  flags['no_new_region_from_initial_absence']=x['initial_any_region_nonempty'] or z['region']['count']==0
  rows.append({'sample_id':sid,'checks':flags,'all_passed':all(flags.values()),'S_gain_vs_A':y['max_all_candidate']-z['max_all_candidate'],'V_gain_vs_A':y['max_vehicle_candidate']-z['max_vehicle_candidate']})
 return {'all_passed':all(x['all_passed'] for x in rows),'mean_S_gain_vs_A':mean([x['S_gain_vs_A'] for x in rows]),'mean_V_gain_vs_A':mean([x['V_gain_vs_A'] for x in rows]),'rows':rows}
def select_confirmation(calibration,groups):
 reviews={g:degradation(calibration,groups['A'],groups[g]) for g in MODIFIERS};eligible=[g for g in MODIFIERS if reviews[g]['all_passed']]
 if eligible:
  best=max(reviews[g]['mean_S_gain_vs_A'] for g in eligible);chosen=next(g for g in MODIFIERS if g in eligible and abs(reviews[g]['mean_S_gain_vs_A']-best)<=1e-12)
 else:chosen='D'
 return {'chosen_group':chosen,'first_pass_eligible':reviews[chosen]['all_passed'],'fallback_D_no_eligible':not eligible,'groups':reviews,'rule':'A always; eligible largest mean actual S gain vsA; tie1e-12 B,C,D; if none D without erasing failed qualification'}
def confirmation_gate(calibration,GS,GV,groups,chosen,repeat_A,repeat_modifier,selection):
 a0=groups['A'];m0=groups[chosen];first=degradation(calibration,a0,m0);second=degradation(calibration,repeat_A,repeat_modifier)
 c={x['sample_id']:x for x in calibration};a={x['sample_id']:x for x in a0};m={x['sample_id']:x for x in m0};ar={x['sample_id']:x for x in repeat_A};mr={x['sample_id']:x for x in repeat_modifier};rows=[]
 for sid in CAMERAS:
  z=c[sid];stable={}
  for metric,margin in [('loss','eL'),('max_vehicle_candidate','eV'),('max_all_candidate','eS')]:
   stable['A_'+metric]=abs(a[sid][metric]-ar[sid][metric])<=z[margin];stable['modifier_'+metric]=abs(m[sid][metric]-mr[sid][metric])<=z[margin]
  substantial=all(x['max_all_candidate']-y['max_all_candidate']>=.05 and x['max_vehicle_candidate']-y['max_vehicle_candidate']>=.05 for x,y in [(a[sid],m[sid]),(ar[sid],mr[sid])])
  new_vehicle=z['initial_both_vehicle_detected'] and a[sid]['matched']['vehicle']>0 and ar[sid]['matched']['vehicle']>0 and m[sid]['matched']['vehicle']==0 and mr[sid]['matched']['vehicle']==0
  new_clear=z['initial_both_region_nonempty'] and a[sid]['region']['count']>0 and ar[sid]['region']['count']>0 and m[sid]['region']['count']==0 and mr[sid]['region']['count']==0
  rows.append({'sample_id':sid,'repeat_checks':stable,'repeat_passed':all(stable.values()),'same_view_substantial_both_metrics_both_passes':substantial,'new_vehicle_suppression_vs_A_and_initial':new_vehicle,'new_all_class_clearance_vs_A_and_initial':new_clear})
 meanchecks={'first_S':first['mean_S_gain_vs_A']>GS,'first_V':first['mean_V_gain_vs_A']>GV,'repeat_S':second['mean_S_gain_vs_A']>GS,'repeat_V':second['mean_V_gain_vs_A']>GV}
 passed=selection['first_pass_eligible'] and first['all_passed'] and second['all_passed'] and all(meanchecks.values()) and any(x['same_view_substantial_both_metrics_both_passes'] for x in rows) and all(x['repeat_passed'] for x in rows)
 return {'confirmed_real_detection_improvement':bool(passed),'eligible_only_for_separately_frozen_expansion_research':bool(passed),'automatic_expansion_allowed':False,'final6_allowed':False,'chosen_group':chosen,'GS':GS,'GV':GV,'mean_checks':meanchecks,'first':first,'confirmation':second,'rows':rows,'all_views_repeat_passed':all(x['repeat_passed'] for x in rows),'new_vehicle_suppression_count':sum(x['new_vehicle_suppression_vs_A_and_initial'] for x in rows),'new_all_class_clearance_count':sum(x['new_all_class_clearance_vs_A_and_initial'] for x in rows)}
