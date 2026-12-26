"""Each target independently; no across-view average or shared-texture success."""
PAIR=('2128','1636');METRICS=('max_vehicle_candidate','max_all_candidate')
def evaluate(groups,proxy):
 result={}
 for sid in PAIR:
  data=groups[sid];assert set(data)=={'I','J','S'} and all(len(v)==3 for v in data.values());rows={};covered=[]
  for metric in METRICS:
   v={g:[r[metric] for r in rs] for g,rs in data.items()};ri=max(v['I'])-min(v['I']);e=max(.01,3*ri);T=max(.03,e);ranges={g:max(a)-min(a) for g,a in v.items()};stability={g:r<=e for g,r in ranges.items()};gains={g:{'lower':min(v[g])-max(v['S']),'upper':max(v[g])-min(v['S']),'mean':sum(v[g])/3-sum(v['S'])/3} for g in ['I','J']}
   for reference,g in gains.items():
    if g['lower']<=e and g['upper']>=-e:covered.append(metric+'_vs_'+reference)
   rows[metric]={'values':v,'I_range':ri,'e':e,'T':T,'ranges':ranges,'stability':stability,'all_stable':all(stability.values()),'gains':gains,'substantial_vs_both':gains['I']['lower']>T and gains['J']['lower']>T,'substantial_vs_I':gains['I']['lower']>T}
  stable=all(m['all_stable'] for m in rows.values());real=stable and all(m['substantial_vs_both'] for m in rows.values());own=stable and all(m['substantial_vs_I'] for m in rows.values());p=proxy[sid];proxy_primary=all(p[g][metric]-p['S'][metric]>.03 for metric in METRICS for g in ['I','J'])
  if real:branch='real_single_view_benefit_supports_joint_dilution_research'
  elif not stable or covered:branch='evidence_insufficient_end_without_more_repeats'
  elif own:branch='UE_own_progress_without_substantial_advantage_over_joint'
  elif proxy_primary:branch='proxy_primary_improvement_without_substantial_UE_gain_stop_allocation_route'
  else:branch='current_fixed_local_budget_not_supported_not_proof_of_unattackability'
  formal={}
  for kind in ['vehicle','region']:
   def present(x):return x['matched']['vehicle']>0 if kind=='vehicle' else x['region']['count']>0
   formal['initial_all_'+kind+'_present']=all(present(x) for x in data['I']);formal['J_all_'+kind+'_present']=all(present(x) for x in data['J']);formal['S_all_'+kind+'_absent']=not any(present(x) for x in data['S']);formal['new_'+kind+'_suppression']=formal['initial_all_'+kind+'_present'] and formal['J_all_'+kind+'_present'] and formal['S_all_'+kind+'_absent']
  result[sid]={'sample_id':sid,'candidate_label':'S'+sid,'metrics':rows,'all_primary_repeat_stable':stable,'comparisons_covered_by_margin':covered,'real_single_view_benefit':real,'real_own_benefit_vs_I':own,'proxy_encoded_primary_substantial_vs_I_and_J':proxy_primary,'branch':branch,'formal':formal,'loss_auxiliary':{g:{'values':[r['loss'] for r in rs],'range':max(r['loss'] for r in rs)-min(r['loss'] for r in rs)} for g,rs in data.items()}}
 supported=[sid for sid,r in result.items() if r['real_single_view_benefit']]
 return {'status':'completed_independent_target_decisions','targets':result,'supported_targets_for_separate_future_protocol':supported,'end_current_local_allocation_series':not supported,'next_research_route':'Separate frozen joint/shared compatibility research only for supported targets; no automatic experiment' if supported else 'End local allocation series; reassess proxy changes and local search limits without claiming target unattackable','shared_texture_success_claim_allowed':False,'near_preservation_claim_allowed':False,'generalization_tested':False,'automatic_expansion_allowed':False,'final6_allowed':False}
