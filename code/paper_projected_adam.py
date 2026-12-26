"""TACO section3.2.5 literal update projection plus explicit feasibility guard.

Paper: u=Adam normalized update; q=clip(u,-T,1-T); T'=T-lr*q.
Those bounds do not guarantee feasibility for a subtractive update. This module
records violating proposals and guards them with a final clamp. It is therefore
named a guarded literal-paper control, never an exact feasibility guarantee.
"""
import math
import torch

class PaperProjectedAdam(torch.optim.Optimizer):
    def __init__(self,params,lr=.006,betas=(.9,.999),eps=1e-8):
        if lr<=0 or eps<=0 or not all(0<=b<1 for b in betas):raise ValueError('Invalid Adam configuration')
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps))
        self.last_projection={}

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():loss=closure()
        total=violations=projected=0
        for group in self.param_groups:
            b1,b2=group['betas']
            for p in group['params']:
                if p.grad is None:continue
                g=p.grad
                if g.is_sparse:raise ValueError('Sparse gradient unsupported')
                if not torch.isfinite(g).all() or not torch.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid texture/gradient')
                state=self.state[p]
                if not state:state.update(step=0,exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
                state['step']+=1;t=state['step']
                state['exp_avg'].mul_(b1).add_(g,alpha=1-b1)
                state['exp_avg_sq'].mul_(b2).addcmul_(g,g,value=1-b2)
                u=(state['exp_avg']/(1-b1**t))/((state['exp_avg_sq']/(1-b2**t)).sqrt()+group['eps'])
                q=torch.minimum(torch.maximum(u,-p),1-p)
                candidate=p-group['lr']*q
                total+=p.numel();violations+=int(((candidate<0)|(candidate>1)).sum());projected+=int((q!=u).sum())
                p.copy_(candidate.clamp(0,1))
        self.last_projection={'elements':total,'literal_proposal_out_of_bounds':violations,'projected_update_elements':projected,
                              'convention':'literal_paper_update_projection_with_explicit_final_feasibility_clamp'}
        return loss

def audit():
    # Boundary counterexamples and an interior update distinguish sign/LR conventions.
    x=torch.nn.Parameter(torch.tensor([0.,1.,.5],dtype=torch.float64));x.grad=torch.tensor([1.,-1.,1.],dtype=x.dtype)
    opt=PaperProjectedAdam([x]);opt.step()
    assert opt.last_projection['literal_proposal_out_of_bounds']==2
    assert torch.allclose(x,torch.tensor([0.,1.,.497],dtype=x.dtype),atol=1e-10,rtol=0)
    y=torch.nn.Parameter(torch.tensor([0.,1.,.5],dtype=torch.float64));y.grad=torch.tensor([1.,-1.,1.],dtype=y.dtype)
    ordinary=torch.optim.Adam([y],lr=.006);ordinary.step()
    with torch.no_grad():y.clamp_(0,1)
    assert abs(float(y[2])-.494)<1e-9
    assert torch.isfinite(x).all() and (x>=0).all() and (x<=1).all()
    # Correcting bounds for a subtractive step gives [ (T-1)/lr, T/lr ].
    # This is equivalent to ordinary Adam followed by box projection, not a new optimizer.
    t=torch.tensor([0.,1.,.5],dtype=torch.float64);u=torch.tensor([1.,-1.,1.],dtype=t.dtype);lr=.006
    correct=torch.minimum(torch.maximum(u,(t-1)/lr),t/lr)
    assert torch.allclose(t-lr*correct,(t-lr*u).clamp(0,1),atol=1e-15,rtol=0)
    return {'status':'passed_sign_learning_rate_and_boundary_audit','guarded_paper_result':x.detach().tolist(),
        'ordinary_adam_clamp_result':y.detach().tolist(),'literal_boundary_violations':2,
        'limits':'A guarded interpretation, not exact unmodified paper implementation. Compare separately with ordinary Adam using identical split, initialization, loss and budget; no attack has run.'}

if __name__=='__main__':
    import json
    print(json.dumps(audit(),indent=2))
