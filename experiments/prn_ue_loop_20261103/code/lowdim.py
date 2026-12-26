"""One fixed RGB low-dimensional representation and UE-feedback sign update."""
import math
import torch
import torch.nn.functional as F

SHAPE=(1,3,16,16)

def rms(x):return torch.sqrt(torch.mean(x.square()))

def texture(initial,coefficients):
    assert tuple(initial.shape)==(1,3,512,512) and tuple(coefficients.shape)==SHAPE
    assert torch.isfinite(initial).all() and torch.isfinite(coefficients).all()
    continuous=(initial+F.interpolate(coefficients,size=(512,512),mode='bilinear',align_corners=False)).clamp(0,1)
    # RGB8 numerical values, identity STE only for the declared PRN prior.
    return continuous+((continuous*255).round()/255-continuous).detach()

def direction(gradient,generator):
    assert tuple(gradient.shape)==SHAPE and torch.isfinite(gradient).all()
    u=(torch.randint(0,2,SHAPE,generator=generator,device='cpu')*2-1).to(gradient.device,gradient.dtype)
    norm=rms(gradient)
    d=u if float(norm)<=1e-12 else .75*gradient/norm+.25*u
    return d/rms(d)

def queries(coefficients,d):
    assert tuple(coefficients.shape)==SHAPE and tuple(d.shape)==SHAPE
    return (coefficients+(2/255)*d).clamp(-1,1),(coefficients-(2/255)*d).clamp(-1,1)

def learning_rate(step):
    assert 1<=step<=64
    return 2/255+(8/255-2/255)*.5*(1+math.cos(math.pi*(step-1)/63))

def feedback_update(coefficients,d,UE_plus,UE_minus,step):
    assert len(UE_plus)==len(UE_minus)==2
    assert all(math.isfinite(x) and 0<=x<=1 for x in UE_plus+UE_minus)
    delta=sum(UE_plus)/2-sum(UE_minus)/2
    sign=1 if delta>0 else -1 if delta<0 else 0
    updated=(coefficients-learning_rate(step)*sign*d).clamp(-1,1)
    assert torch.isfinite(updated).all()
    return updated,{'UE_plus_mean':sum(UE_plus)/2,'UE_minus_mean':sum(UE_minus)/2,
                    'actual_UE_loss_difference':delta,'directional_derivative_nominal':delta/(4/255),
                    'update_sign':sign,'eta':learning_rate(step),'zero_update':sign==0,
                    'coefficient_update_RMS':float(rms(updated-coefficients))}
