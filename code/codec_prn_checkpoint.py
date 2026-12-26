"""Codec-policy-specific checkpoint ID prevents silent legacy uncoded inference."""
import torch
from prn_texture_preserve import TexturePreservingPRN
ARCHITECTURE='lit_gray_frequency_preserving_prn_ue55_platformdata_v1'
POLICY='reference_original_native_asset_mip0_and_png512_actual_ue_oodle_v1'
def load_codec_checkpoint(path,device):
    state=torch.load(path,map_location='cpu',weights_only=True);config=state.get('config',{})
    if config.get('architecture')!=ARCHITECTURE or config.get('input_codec_policy')!=POLICY:raise ValueError('Explicit actual-UE-codec checkpoint policy required')
    model=TexturePreservingPRN().to(device).eval();model.load_state_dict(state['model_state_dict'],strict=True);return model
