"""One bounded scale rule. No detector/UE-dependent weights or gradient surgery."""
import numpy as np
CAMERAS=('3365','2128','1636')
FLOOR=1e-6
MIN_SCALE=1/64
MAX_SCALE=8.
def aggregate(gradients,balanced):
 if set(gradients)!=set(CAMERAS):raise ValueError('Expected exactly3 frozen developers')
 arrays={k:np.asarray(gradients[k],dtype=np.float64) for k in CAMERAS}
 if any(g.shape!=(512,512,3) or not np.isfinite(g).all() for g in arrays.values()):raise ValueError('Invalid/nonfinite gradient')
 rms={k:float(np.sqrt(np.mean(g*g))) for k,g in arrays.items()}
 if any(r<FLOOR or r>1e3 for r in rms.values()):raise ValueError('Unsafe view gradient scale; stop without amplification/search')
 target=float(np.median(list(rms.values())));scales={k:float(np.clip(target/max(r,FLOOR),MIN_SCALE,MAX_SCALE)) if balanced else 1. for k,r in rms.items()}
 result=sum(scales[k]*arrays[k] for k in CAMERAS)/3
 if not np.isfinite(result).all() or np.sqrt(np.mean(result*result))<FLOOR:raise ValueError('Unsafe/cancelling aggregate; stop')
 n=float(np.sum(result*result));shares={k:float(np.sum(scales[k]*arrays[k]*result)/(3*n)) for k in CAMERAS}
 return result,{'view_RMS':rms,'median_target_RMS':target,'scales':scales,'bounded_amplification':MAX_SCALE,'floor':FLOOR,'normalized_RMS':{k:rms[k]*scales[k] for k in CAMERAS},'aggregate_projection_shares':shares}
