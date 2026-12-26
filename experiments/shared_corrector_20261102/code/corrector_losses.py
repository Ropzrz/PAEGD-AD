"""Shared image fitting objectives, normalized per editable RGB support."""
import torch

def masked_charbonnier(predicted,target,editable):
    assert predicted.shape==target.shape and editable.shape==predicted[:,:1].shape
    count=editable.sum()*predicted.shape[1]
    assert count>0
    value=torch.sqrt((predicted-target).square()+1e-6)-.001
    return (value*editable).sum()/count

def response_loss(predicted_a,predicted_b,target_a,target_b,editable):
    # Same camera, two different texture SHAs. Caller must prove pairing.
    return masked_charbonnier(predicted_b-predicted_a,target_b-target_a,editable)

def three_term_objective(predicted,target,editable,response,anchor_predicted,anchor_target,anchor_editable):
    appearance=masked_charbonnier(predicted,target,editable)
    anchor=masked_charbonnier(anchor_predicted,anchor_target,anchor_editable)
    return appearance+response+.25*anchor,{'appearance':appearance,'response':response,'original_anchor':anchor}
