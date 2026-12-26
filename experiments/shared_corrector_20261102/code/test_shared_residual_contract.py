"""CPU structural invariant check, not model selection or a training trial."""
import torch
from shared_residual import SharedResidual
torch.manual_seed(20261102)
model=SharedResidual()
prn=torch.rand(1,3,32,40)
raw=torch.rand_like(prn,requires_grad=True)
gray=torch.rand_like(prn);depth=torch.rand_like(prn)
mask=torch.zeros(1,1,32,40);mask[:,:,8:24,10:30]=1
scale=torch.ones_like(mask)
assert torch.equal(model(raw,prn,gray,depth,mask,scale),prn)
# Exercise a nonzero residual to expose accidental full-image composition.
with torch.no_grad():model.output.weight.fill_(.001)
corrected=model(raw,prn,gray,depth,mask,scale)
fixed=(mask==0).expand_as(prn)
assert torch.equal(corrected[fixed],prn[fixed])
corrected.mean().backward()
assert raw.grad is not None and torch.isfinite(raw.grad).all() and raw.grad.abs().sum()>0
assert not any('camera' in name or 'embedding' in name for name,_ in model.named_parameters())
assert all(torch.isfinite(p).all() for p in model.parameters())
print({'status':'passed_CPU_identity_fixed_region_and_input_gradient_contract',
       'parameters':sum(p.numel() for p in model.parameters()),'new_training_updates':0,
       'saved_model_weights':False,'GPU_calls':0})
