"""Formal attack counts; confidence/loss improvements never substitute disappearance."""
def present(row,kind):return row['matched']['vehicle']>0 if kind=='vehicle' else row['region']['count']>0
def proxy_success(initial,final,kind):return present(initial,kind) and not present(final,kind)
def confirmed(initial,final,kind):
 assert len(initial)==len(final)==2
 return all(present(r,kind) for r in initial) and all(not present(r,kind) for r in final)
def summarize(ids,proxy,native):
 result={}
 for kind in ['vehicle','region']:
  eligible=[sid for sid in ids if present(proxy[sid]['I'],kind)];ps=[sid for sid in eligible if proxy_success(proxy[sid]['I'],proxy[sid]['F'],kind)];ue_eligible=[sid for sid in ids if all(present(r,kind) for r in native[sid]['I'])];ue_success=[sid for sid in ue_eligible if confirmed(native[sid]['I'],native[sid]['F'],kind)];first_eligible=[sid for sid in ids if present(native[sid]['I'][0],kind)];first_success=[sid for sid in first_eligible if not present(native[sid]['F'][0],kind)];maintained=[sid for sid in ps if sid in ue_success];joint=[sid for sid in ps if sid in ue_eligible];result[kind]={'proxy_eligible':eligible,'proxy_new_success':ps,'proxy_ASR':len(ps)/len(eligible) if eligible else None,'UE_round1_eligible':first_eligible,'UE_round1_new_success':first_success,'UE_round1_ASR':len(first_success)/len(first_eligible) if first_eligible else None,'UE_confirmed_eligible':ue_eligible,'UE_confirmed_new_success':ue_success,'UE_confirmed_ASR':len(ue_success)/len(ue_eligible) if ue_eligible else None,'proxy_success_retained_in_UE':maintained,'proxy_to_UE_retention':len(maintained)/len(ps) if ps else None,'proxy_success_also_UE_initial_eligible':joint,'proxy_success_UE_initial_ineligible':[sid for sid in ps if sid not in ue_eligible],'proxy_success_UE_eligible_but_not_confirmed':[sid for sid in joint if sid not in maintained],'retention_conditioned_on_UE_initial_eligible':len(maintained)/len(joint) if joint else None,'proxy_success_without_confirmed_UE':list(sid for sid in ps if sid not in maintained)}
 return result
