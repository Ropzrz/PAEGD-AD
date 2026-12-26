"""Frozen BF/I paired outcomes and corresponding PRN/UE success; missing != zero."""
def ratio(n,d):return n/d if d else None
def present(row,kind):
 assert row is not None
 return row['matched']['vehicle']>0 if kind=='vehicle' else row['region']['count']>0
def summarize(ids,proxy_base,proxy_final,native_base,native_final):
 result={'all_frozen_ids':list(ids),'complete_native_pair_ids':[],'incomplete_native_pair_ids':[]}
 complete=[sid for sid in ids if all(r is not None for r in native_base[sid]+native_final[sid])]
 result['complete_native_pair_ids']=complete;result['incomplete_native_pair_ids']=[s for s in ids if s not in complete]
 for kind in ['vehicle','region']:
  pe=[s for s in ids if present(proxy_base[s],kind)];ps=[s for s in pe if not present(proxy_final[s],kind)]
  bi=[s for s in ids if all(r is not None for r in native_base[s])];ue=[s for s in bi if all(present(r,kind) for r in native_base[s])];ec=[s for s in ue if s in complete];us=[s for s in ec if all(not present(r,kind) for r in native_final[s])]
  joint=[s for s in complete if s in pe and s in ue];js=[s for s in joint if s in ps and s in us]
  retained=[s for s in ps if s in us];unknown=[s for s in ps if s not in complete]
  result[kind]={'PRN_eligible':pe,'PRN_success':ps,'PRN_ASR':ratio(len(ps),len(pe)),
   'PRN_initial_miss':[s for s in ids if s not in pe],
   'UE_initial_known_eligible':ue,'UE_initial_observations_missing':[s for s in ids if s not in bi],
   'UE_initial_stable_miss':[s for s in bi if all(not present(r,kind) for r in native_base[s])],
   'UE_initial_unstable':[s for s in bi if any(present(r,kind) for r in native_base[s]) and s not in ue],
   'UE_eligible_complete':ec,'UE_confirmed_success':us,'UE_ASR_complete_pairs':ratio(len(us),len(ec)),
   'UE_incomplete_known_eligible':[s for s in ue if s not in complete],
   'corresponding_dual_domain_eligible':joint,'corresponding_dual_domain_success':js,
   'corresponding_dual_domain_rate':ratio(len(js),len(joint)),
   'proxy_success_UE_retained':retained,'proxy_success_UE_incomplete':unknown,
   'proxy_success_UE_initial_ineligible_complete':[s for s in ps if s in complete and s not in ue],
   'proxy_success_UE_eligible_but_failed':[s for s in ps if s in ec and s not in us],
   'retention_all_proxy_success':None if unknown else ratio(len(retained),len(ps)),
   'retention_bounds_with_missing':[ratio(len(retained),len(ps)),ratio(len(retained)+len(unknown),len(ps))]}
 return result
def rank_development(summary,native_rows,step):
 v=summary['vehicle']['corresponding_dual_domain_rate'];r=summary['region']['corresponding_dual_domain_rate'];v=0. if v is None else v;r=0. if r is None else r
 assert native_rows and all(row is not None for row in native_rows)
 return [-min(v,r),-(v+r),sum(row['max_all_candidate'] for row in native_rows)/len(native_rows),step]
def engineering_target(summary):
 rates={kind:summary[kind]['corresponding_dual_domain_rate'] for kind in ['vehicle','region']}
 return {'comparison':'BF_to_F','threshold':.5,'rates':rates,
  'vehicle_passed':None if rates['vehicle'] is None else rates['vehicle']>=.5,
  'region_passed':None if rates['region'] is None else rates['region']>=.5,
  'both_passed':None if any(v is None for v in rates.values()) else all(v>=.5 for v in rates.values()),
  'scope':'Conditional on per-kind BF detected in both domains and complete native BF/F observations; not a paper-equivalence, full-population or statistical claim.',
  'incomplete_native_pairs':summary['incomplete_native_pair_ids']}
