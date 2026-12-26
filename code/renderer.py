import math

import torch
import torch.nn as nn
from pytorch3d.ops import interpolate_face_attributes
from pytorch3d.io import load_obj
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    RasterizationSettings, MeshRenderer, MeshRasterizer,
    SoftPhongShader, TexturesUV, FoVPerspectiveCameras,
    AmbientLights, BlendParams, look_at_view_transform
)
from uv_sampling import sample_repeat_uv
from editable_regions import verified_face_slots, visible_regions


class RepeatingTexturesUV(TexturesUV):
    """Repeat after fragment UV interpolation, preserving triangles across tiles."""

    def sample_textures(self, fragments, **kwargs):
        maps = self.maps_padded()
        if maps.ndim != 4:
            raise ValueError('RepeatingTexturesUV currently supports one texture map per mesh')
        if self.isempty():
            return maps.new_zeros((*fragments.pix_to_face.shape, maps.shape[-1]))
        face_uvs = torch.cat([uvs[faces] for uvs, faces in
                              zip(self.verts_uvs_list(), self.faces_uvs_list())])
        pixels = interpolate_face_attributes(fragments.pix_to_face, fragments.bary_coords, face_uvs)
        texels = sample_repeat_uv(maps.permute(0, 3, 1, 2), pixels)
        return texels.masked_fill((fragments.pix_to_face < 0).unsqueeze(-1), 0)

class DifferentiableRenderer(nn.Module):
    def __init__(self, obj_path, device, image_size=(1080, 1920), horizontal_fov=90.0, ue_units_per_obj_unit=120.5, uv_mode="legacy_clamp", material_mapping=None):
        super().__init__()
        self.device = device
        self.image_size = tuple(image_size)
        self.ue_units_per_obj_unit = float(ue_units_per_obj_unit)
        if uv_mode not in ("legacy_clamp", "repeat"):
            raise ValueError('uv_mode must be legacy_clamp or repeat')
        # Existing PRN checkpoints were trained on the clamped mapping. Keep
        # their input distribution unchanged unless repeat is explicitly chosen.
        self.uv_mode = uv_mode
        if len(self.image_size) != 2 or min(self.image_size) < 1:
            raise ValueError("image_size must be a positive (height, width) pair")
        if not 0.0 < horizontal_fov < 180.0:
            raise ValueError("horizontal_fov must be between 0 and 180 degrees")
        # UE camera FOV is horizontal; FoVPerspectiveCameras expects vertical FOV.
        height, width = self.image_size
        self.vertical_fov = math.degrees(
            2.0 * math.atan(math.tan(math.radians(horizontal_fov) / 2.0) * height / width)
        )
        
        verts, faces, aux = load_obj(obj_path)
        obj_to_p3d = torch.tensor(
            [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=device,
        )
        # The source OBJ is Y-up (its vertices span ~3 m on Y), while UE is
        # Z-up. Map OBJ X-forward/Y-up/Z-sideways into PyTorch3D's
        # X-left/Y-up/Z-forward basis. This is a proper rotation, so face
        # winding must remain unchanged. Camera positions use the separate
        # UE_TO_P3D transform in dataset.py.
        self.verts = verts.to(device) @ obj_to_p3d.T
        self.faces = faces.verts_idx.to(device)
        self.material_mapping = None
        if material_mapping is not None:
            slots, self.material_mapping = verified_face_slots(obj_path, material_mapping, self.faces)
            self.register_buffer('face_slots', slots.to(device))
        if aux.verts_uvs is None or aux.verts_uvs.numel() == 0:
            raise ValueError('OBJ has no UV coordinates')
        original_uvs = aux.verts_uvs.to(device)
        self.verts_uvs = original_uvs.clamp(0.0, 1.0) if uv_mode == 'legacy_clamp' else original_uvs
        self.faces_uvs = faces.textures_idx.to(device).clone()
        if uv_mode == 'repeat' and (self.faces_uvs < 0).any():
            raise ValueError('Repeat mapping requires valid UV indices on every face')
        self.faces_uvs[self.faces_uvs == -1] = 0

        raster_settings = RasterizationSettings(
            image_size=self.image_size,
            blur_radius=0.0, 
            faces_per_pixel=1, 
            bin_size=0,
            max_faces_per_bin=100000 
        )

        blend_params = BlendParams(background_color=(0.0, 0.0, 0.0))
        self.lights = AmbientLights(device=device, ambient_color=((1.0, 1.0, 1.0),)) 

        self.renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=None, raster_settings=raster_settings),
            shader=SoftPhongShader(device=device, cameras=None, lights=self.lights, blend_params=blend_params)
        )

    def forward(self, texture_tensor, eye, at, return_alpha=False, return_regions=False):
        if return_regions and self.material_mapping is None:
            raise ValueError('return_regions requires a verified material mapping')
        if return_alpha and return_regions:
            raise ValueError('Choose return_alpha or return_regions')
        batch_size = texture_tensor.shape[0]
        texture_tensor = texture_tensor.to(self.device)
        eye = eye.to(self.device, dtype=torch.float32).reshape(batch_size, 3)
        at = at.to(self.device, dtype=torch.float32).reshape(batch_size, 3)

        if texture_tensor.dim() == 4 and texture_tensor.shape[1] == 3:
            texture_tensor = texture_tensor.permute(0, 2, 3, 1)

        texture_class = RepeatingTexturesUV if self.uv_mode == 'repeat' else TexturesUV
        texture_options = {'align_corners': False} if self.uv_mode == 'repeat' else {}
        textures = texture_class(
            maps=texture_tensor,
            faces_uvs=self.faces_uvs.unsqueeze(0).expand(batch_size, -1, -1),
            verts_uvs=self.verts_uvs.unsqueeze(0).expand(batch_size, -1, -1),
            padding_mode="border",
            **texture_options,
        )

        meshes = Meshes(
            verts=self.verts.unsqueeze(0).expand(batch_size, -1, -1),
            faces=self.faces.unsqueeze(0).expand(batch_size, -1, -1),
            textures=textures
        )

        R, T = look_at_view_transform(eye=eye, at=at)

        cameras = FoVPerspectiveCameras(
            device=self.device, R=R, T=T, fov=self.vertical_fov, degrees=True,
            znear=0.01, zfar=100000.0
        )

        if return_regions:
            fragments = self.renderer.rasterizer(meshes, cameras=cameras)
            rendered_images = self.renderer.shader(fragments, meshes, cameras=cameras, lights=self.lights)
            regions = visible_regions(fragments.pix_to_face, self.face_slots,
                                      self.material_mapping['editable_ue_slots'])
        else:
            rendered_images = self.renderer(meshes, cameras=cameras, lights=self.lights)
        rendered_rgb = rendered_images[..., :3].permute(0, 3, 1, 2)
        if return_regions:
            return rendered_rgb, regions
        if return_alpha:
            rendered_alpha = rendered_images[..., 3:4].permute(0, 3, 1, 2)
            return rendered_rgb, rendered_alpha
        return rendered_rgb
