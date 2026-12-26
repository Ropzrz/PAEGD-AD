"""Only the two preregistered changes; original loss and update rules live elsewhere."""
import math
import torch
import torch.nn.functional as F
SURVIVAL_WEIGHT=10.
SAFETY_PROBABILITY=.20
AGGREGATION_TEMPERATURE=.01
HINGE_TEMPERATURE=.05
def survival_term(output,frozen_candidates):
 p=output[0] if isinstance(output,(tuple,list)) else output
 if p.ndim!=3 or p.shape[:2]!=(1,84):raise ValueError('Expected decoded80-class YOLO candidate tensor')
 selected=frozen_candidates.detach().to(device=p.device,dtype=torch.bool)
 if selected.shape!=(p.shape[2],) or not selected.any():raise ValueError('Missing pre-frozen proxy candidate set')
 scores=p[0,4:].T[selected]
 if not torch.isfinite(scores).all() or scores.detach().min()<0 or scores.detach().max()>1:raise ValueError('Invalid decoded probabilities')
 individual=-torch.log1p(-scores.clamp(max=1-1e-6))
 smooth_max=AGGREGATION_TEMPERATURE*torch.logsumexp(individual.flatten()/AGGREGATION_TEMPERATURE,dim=0)
 margin=-math.log1p(-SAFETY_PROBABILITY)
 value=HINGE_TEMPERATURE*F.softplus((smooth_max-margin)/HINGE_TEMPERATURE)
 return value
def anchored_image(proxy,proxy_at_start,actual_at_start,editable):
 if proxy.shape!=proxy_at_start.shape or proxy.shape!=actual_at_start.shape or editable.shape!=proxy[:,:1].shape:raise ValueError('Anchoring shapes differ')
 if proxy.ndim!=4 or proxy.shape[1]!=3:raise ValueError('Expected BCHW RGB scene')
 if not torch.isfinite(actual_at_start).all() or actual_at_start.min()<0 or actual_at_start.max()>1:raise ValueError('Invalid actual UE RGB')
 mask=editable.detach().to(dtype=proxy.dtype)
 if not torch.all((mask==0)|(mask==1)):raise ValueError('Editable mask must be fixed binary')
 return (actual_at_start.detach()+mask*(proxy-proxy_at_start.detach())).clamp(0,1)
