"""Single-factor residency floor probe; production sampler/geometry unchanged."""
from localization_math import raster_context
from localization_math import sample as original_sample
from uv_sampling import sample_repeat_uv

def sample(mips,context,mode):
    if mode=='resident_base_mip':
        # Actual bound texture RHI size, observed at development-camera draw.
        # Not a claim to reproduce subsequent implicit LOD/anisotropic/TAA use.
        level=context['observed_resident_base_mip']
        if not 0<=level<len(mips):raise ValueError('Invalid observed resident mip')
        texture=sample_repeat_uv(mips[level],context['uv'])
        return texture[...,0,:].permute(0,3,1,2)*context['regions']['alpha']
    return original_sample(mips,context,mode)
