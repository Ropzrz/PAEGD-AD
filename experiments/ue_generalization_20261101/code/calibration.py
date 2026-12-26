"""Frozen RGB8 residual calibration; a local image model, never a UE derivative."""
import math
import torch

def quantize_ste(image):
 coded=(image*255).round().clamp(0,255)/255
 return image+(coded-image).detach()

def canonical_value(live,canonical):
 """One saved FP32/RGB8 numerical forward, with explicitly live surrogate VJP.

 This avoids separate GPU replays disagreeing at RGB8 half-round boundaries.
 It never makes a legacy replay bit-identical or changes a detector threshold.
 """
 if live.shape!=canonical.shape:raise ValueError('Canonical forward shape differs')
 return canonical.detach()+(live-live.detach())

def calibrated_image(proxy,proxy_at_anchor,actual_at_anchor,editable):
 if proxy.ndim!=4 or proxy.shape[1]!=3 or proxy.shape!=proxy_at_anchor.shape or proxy.shape!=actual_at_anchor.shape or editable.shape!=proxy[:,:1].shape:raise ValueError('Expected consistent BCHW RGB/mask')
 if not all(torch.isfinite(x).all() for x in [proxy,proxy_at_anchor,actual_at_anchor,editable]):raise ValueError('Nonfinite calibration input')
 if not torch.all((editable==0)|(editable==1)):raise ValueError('Expected fixed binary editable region')
 anchor=quantize_ste(proxy_at_anchor.detach());actual=actual_at_anchor.detach();mask=editable.detach().to(proxy.dtype)
 if actual.min()<0 or actual.max()>1:raise ValueError('UE base outside RGB box')
 return quantize_ste((actual+mask*(quantize_ste(proxy)-anchor)).clamp(0,1))

def worst_index(values):
 if not values or not all(math.isfinite(x) for x in values):raise ValueError('Empty/nonfinite robust condition losses')
 return max(range(len(values)),key=lambda i:values[i])
