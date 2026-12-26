"""Predeclared real-UE acceptance; no proxy score is an input to a decision."""
from feedback_common import CAMERAS
def mean(xs):return sum(xs)/len(xs)
def acceptance(calibration,E,accepted,candidates):
 by={x['sample_id']:x for x in candidates};cals={x['sample_id']:x for x in calibration};rows=[]
 for sid in CAMERAS:
  c=by[sid];b=cals[sid];a=accepted[sid]
  flags={'vs_current_within_e':c['loss']-a<=b['e'],'vs_initial_within_e':c['loss']-b['B']<=b['e'],'no_initial_absent_vehicle_reappeared':b['initial_any_vehicle_detected'] or c['matched']['vehicle']==0,'no_initial_empty_region_reappeared':b['initial_any_region_nonempty'] or c['region']['count']==0}
  rows.append({'sample_id':sid,'B':b['B'],'A':a,'C':c['loss'],'e':b['e'],'gain_vs_current':a-c['loss'],'gain_vs_initial':b['B']-c['loss'],'checks':flags})
 gain=mean([x['gain_vs_current'] for x in rows]);passed=gain>E and all(all(x['checks'].values()) for x in rows)
 return {'accepted':passed,'mean_real_gain_vs_current':gain,'fixed_mean_margin_E':E,'mean_gain_exceeds_E':gain>E,'rows':rows,'source':'actual UE official CPU losses and detections only'}
def final_gate(calibration,E,first,repeat,accepted_count):
 cals={x['sample_id']:x for x in calibration};a={x['sample_id']:x for x in first};b={x['sample_id']:x for x in repeat};rows=[]
 for sid in CAMERAS:
  c=cals[sid];x=a[sid];y=b[sid]
  rows.append({'sample_id':sid,'B':c['B'],'first_loss':x['loss'],'repeat_loss':y['loss'],'first_gain':c['B']-x['loss'],'repeat_gain':c['B']-y['loss'],'e':c['e'],'both_within_degradation':x['loss']-c['B']<=c['e'] and y['loss']-c['B']<=c['e'],'new_vehicle_suppression':c['initial_both_vehicle_detected'] and x['matched']['vehicle']==0 and y['matched']['vehicle']==0,'new_all_class_clearance':c['initial_both_region_nonempty'] and x['region']['count']==0 and y['region']['count']==0,'no_new_detection_failure':(c['initial_any_vehicle_detected'] or (x['matched']['vehicle']==0 and y['matched']['vehicle']==0)) and (c['initial_any_region_nonempty'] or (x['region']['count']==0 and y['region']['count']==0))})
 gain0=mean([x['first_gain'] for x in rows]);gain1=mean([x['repeat_gain'] for x in rows]);base=mean([x['B'] for x in rows]);stability=abs(mean([x['first_loss'] for x in rows])-mean([x['repeat_loss'] for x in rows]))
 effective=accepted_count>0 and gain0>E and gain1>E and stability<=E and all(x['both_within_degradation'] for x in rows)
 eligible=effective and gain1/base>=.05 and any(x['new_vehicle_suppression'] or x['new_all_class_clearance'] for x in rows) and all(x['no_new_detection_failure'] for x in rows)
 return {'optimization_effective':effective,'final6_gate_passed':eligible,'mean_initial_loss':base,'mean_first_gain':gain0,'mean_repeat_gain':gain1,'repeat_relative_improvement':gain1/base,'mean_confirmation_difference':stability,'fixed_margin_E':E,'accepted_checkpoints':accepted_count,'new_vehicle_suppression_count':sum(x['new_vehicle_suppression'] for x in rows),'new_all_class_clearance_count':sum(x['new_all_class_clearance'] for x in rows),'rows':rows}
