import torch
from renderer import RepeatingTexturesUV
from editable_regions import visible_regions,editable_mask
from pytorch3d.structures import Meshes
from pytorch3d.renderer import look_at_view_transform,FoVPerspectiveCameras
from pytorch3d.ops import interpolate_face_attributes

def context(renderer,s):
 r=renderer;device=r.device
 with torch.no_grad():
  texture=RepeatingTexturesUV(maps=torch.ones((1,512,512,3),device=device),faces_uvs=r.faces_uvs[None],verts_uvs=r.verts_uvs[None],padding_mode='border',align_corners=False)
  mesh=Meshes(verts=[r.verts],faces=[r.faces],textures=texture)
  rot,trans=look_at_view_transform(eye=s['camera_params']['eye'][None].to(device),at=s['camera_params']['at'][None].to(device))
  camera=FoVPerspectiveCameras(device=device,R=rot,T=trans,fov=r.vertical_fov,degrees=True,znear=.01,zfar=100000.)
  fragments=r.renderer.rasterizer(mesh,cameras=camera)
  uv=interpolate_face_attributes(fragments.pix_to_face,fragments.bary_coords,r.verts_uvs[r.faces_uvs])
  regions=visible_regions(fragments.pix_to_face,r.face_slots,r.material_mapping['editable_ue_slots'])
  region=editable_mask(regions['editable_mask'],s['mask'][None].to(device))
  return {'uv':uv.detach(),'alpha':regions['alpha'].detach(),'region':region.detach()}
