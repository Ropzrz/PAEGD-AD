import torch
import torch.nn as nn

from pytorch3d.io import load_obj
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    RasterizationSettings,
    MeshRasterizer,
    FoVPerspectiveCameras,
    look_at_view_transform,
)


class PoseMaskRenderer(nn.Module):
    def __init__(self, obj_path, device, image_size=(360, 640)):
        super().__init__()
        self.device = device
        self.image_size = image_size

        verts, faces, _ = load_obj(obj_path)
        self.base_verts = verts.to(device)
        self.faces = faces.verts_idx.to(device)

        raster_settings = RasterizationSettings(
            image_size=image_size,
            blur_radius=0.0,
            faces_per_pixel=1,
        )

        self.rasterizer = MeshRasterizer(
            cameras=None,
            raster_settings=raster_settings
        )

    def forward(self, eye, at=None, up=None, fov=60.0, mesh_scale=1.0):
        batch_size = eye.shape[0]

        if at is None:
            at = torch.zeros((batch_size, 3), dtype=torch.float32, device=self.device)
        if up is None:
            up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=self.device).expand(batch_size, -1)

        eye = eye.to(self.device).float()
        at = at.to(self.device).float()
        up = up.to(self.device).float()

        verts = self.base_verts * float(mesh_scale)

        meshes = Meshes(
            verts=verts.unsqueeze(0).expand(batch_size, -1, -1),
            faces=self.faces.unsqueeze(0).expand(batch_size, -1, -1),
        )

        R, T = look_at_view_transform(
            eye=eye,
            at=at,
            up=up,
            device=self.device
        )

        cameras = FoVPerspectiveCameras(
            device=self.device,
            R=R,
            T=T,
            fov=float(fov),
            degrees=True,
            znear=0.01,
            zfar=100000.0,
            aspect_ratio=1.0
        )

        fragments = self.rasterizer(meshes, cameras=cameras)

        # pix_to_face[..., 0] >= 0 说明该像素被三角面覆盖
        mask = (fragments.pix_to_face[..., 0] >= 0).float()   # [B,H,W]
        mask = mask.unsqueeze(1)  # [B,1,H,W]

        # 为了可视化，顺手生成一个白色轮廓图
        vis = mask.repeat(1, 3, 1, 1) * 0.85

        return vis, mask