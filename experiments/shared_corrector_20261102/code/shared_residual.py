"""Single shared spatial residual; no camera keys, embeddings, or mutable per-view state."""
import torch
from torch import nn

class SharedResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Conv2d(14,32,1)
        self.blocks=nn.ModuleList([
            nn.Sequential(nn.Conv2d(32,32,3,padding=d,dilation=d,groups=32),
                          nn.SiLU(),nn.Conv2d(32,32,1),nn.SiLU())
            for d in (1,2,4)])
        self.output=nn.Conv2d(32,3,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,coded_render,prn,gray,depth,editable,resident_scale):
        # All inputs are spatial signals. IDs belong in provenance, never in this API.
        assert coded_render.shape==prn.shape==gray.shape==depth.shape
        assert prn.shape[1]==3 and editable.shape[1]==resident_scale.shape[1]==1
        z=self.input(torch.cat((coded_render,prn,gray,depth,editable,resident_scale),1))
        for block in self.blocks:z=z+block(z)
        residual=.25*torch.tanh(self.output(z))
        # Multiply after every spatial operation; fixed parts exactly retain frozen PRN.
        corrected=(prn+editable*residual).clamp(0,1)
        return torch.where(editable>0,corrected,prn)
