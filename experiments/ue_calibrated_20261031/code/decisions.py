"""Preregistered UE development acceptance. No proxy score can admit a candidate."""
import math

KINDS=('vehicle','region')
def present(row,kind):return row['matched']['vehicle']>0 if kind=='vehicle' else row['region']['count']>0
def judge(reference,candidate):
 if set(reference)!=set(candidate) or len(reference)!=12:raise ValueError('Must evaluate all fixed12')
 new={k:[] for k in KINDS};failures=[];per_view={}
 for sid,baseline in reference.items():
  if len(baseline)!=2:raise ValueError('Two exact T0 native repeats required')
  row=candidate[sid];detail={}
  for kind in KINDS:
   eligible=all(present(x,kind) for x in baseline);absent=all(not present(x,kind) for x in baseline)
   if eligible and not present(row,kind):new[kind].append(sid)
   if absent and present(row,kind):failures.append({'view':sid,'reason':'lost_baseline_stable_clear','kind':kind})
   detail[kind]={'baseline_eligible':eligible,'baseline_stable_clear':absent,'candidate_present':present(row,kind)}
  for key in ['max_vehicle_candidate','max_all_candidate']:
   values=[x[key] for x in baseline];margin=.03+max(.01,2*abs(values[0]-values[1]));ceiling=max(values)+margin
   if not math.isfinite(row[key]) or row[key]>ceiling:failures.append({'view':sid,'reason':'per_view_raw_degradation','metric':key,'value':row[key],'ceiling':ceiling})
   detail[key]={'value':row[key],'baseline':values,'margin':margin,'ceiling':ceiling}
  per_view[sid]=detail
 if not any(new.values()):failures.append({'reason':'no_new_formal_region_or_vehicle_success'})
 score=[-len(new['region']),-len(new['vehicle']),max(x['max_all_candidate'] for x in candidate.values()),sum(x['max_all_candidate'] for x in candidate.values())/12]
 return {'accepted':not failures,'new_success':new,'failures':failures,'per_view':per_view,'rank_without_step':score}

def choose(reference,candidates):
 judged={str(step):judge(reference,rows) for step,rows in candidates.items()}
 accepted=[k for k,v in judged.items() if v['accepted']]
 selected=min(accepted,key=lambda k:tuple([*judged[k]['rank_without_step'],int(k)])) if accepted else None
 return {'selected_step':int(selected) if selected else None,'all_candidates':judged,'fallback_to_T0':selected is None}

def confirmation(reference,candidate_repeats):
 if any(len(rows)!=2 for rows in candidate_repeats.values()):raise ValueError('Exactlytwo candidate native observations required')
 rounds=[judge(reference,{sid:rows[i] for sid,rows in candidate_repeats.items()}) for i in [0,1]]
 new={k:[sid for sid in reference if all(present(r,k) for r in reference[sid]) and all(not present(r,k) for r in candidate_repeats[sid])] for k in KINDS}
 gate=all(r['accepted'] for r in rounds) and (len(new['region'])>=2 or len(new['vehicle'])>=2)
 return {'open_new_test_gate':gate,'confirmed_new_success':new,'round_reviews':rounds,'alternate_candidate_allowed':False}
