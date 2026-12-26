"""Learned low-frequency RGB correction with texture and lit-detail bypasses."""
import torch
from torch import nn
from torch.nn import functional as F

from prn_network import PRN

ARCHITECTURE = 'lit_gray_frequency_preserving_prn_v1'


class TexturePreservingPRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = PRN()
        self.texture_strength = nn.Parameter(torch.ones(1, 3, 1, 1))
        self.lighting_strength = nn.Parameter(torch.ones(1, 3, 1, 1))

    @staticmethod
    def low(image):
        return F.avg_pool2d(F.pad(image, (2,2,2,2), mode='reflect'), 5, stride=1)

    def forward(self, inputs, gray, depth):
        predicted_low = self.low(self.base(inputs, gray, depth))
        input_low = self.low(inputs)
        gray_low = self.low(gray)
        texture_gain = (predicted_low/input_low.clamp_min(.05)).clamp(0., 4.)
        lighting_gain = (predicted_low/gray_low.clamp_min(.05)).clamp(0., 4.)
        output = (predicted_low
                  + self.texture_strength.clamp(0.,2.)*texture_gain*(inputs-input_low)
                  + self.lighting_strength.clamp(0.,2.)*lighting_gain*(gray-gray_low))
        return output.clamp(0., 1.)


def load_checkpoint(path, device, initialize_from_rgb=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = TexturePreservingPRN().to(device).eval()
    if state.get('config', {}).get('architecture') == ARCHITECTURE:
        model.load_state_dict(state['model_state_dict'], strict=True)
    elif initialize_from_rgb:
        model.base.load_state_dict(state['model_state_dict'], strict=True)
    else:
        raise ValueError('Texture-preserving checkpoint architecture missing')
    return model
