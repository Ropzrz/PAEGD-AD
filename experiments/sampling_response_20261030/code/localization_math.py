"""Isolated diagnostic samplers; production geometry and UV code are read-only."""
import torch
import torch.nn.functional as F
from pytorch3d.structures import Meshes
from pytorch3d.renderer import FoVPerspectiveCameras,look_at_view_transform
from pytorch3d.ops import interpolate_face_attributes
from renderer import RepeatingTexturesUV
from editable_regions import visible_regions
from uv_sampling import sample_repeat_uv

def srgb_to_linear(x):return torch.where(x<=.04045,x/12.92,((x+.055)/1.055).pow(2.4))
def linear_to_srgb(x):
    x=x.clamp_min(0)
    return torch.where(x<=.0031308,12.92*x,1.055*x.clamp_min(1e-12).pow(1/2.4)-.055)

def raster_context(renderer,eye,at):
    r=renderer;device=r.device
    dummy=torch.ones((1,512,512,3),device=device)
    texture=RepeatingTexturesUV(maps=dummy,faces_uvs=r.faces_uvs[None],verts_uvs=r.verts_uvs[None],padding_mode='border',align_corners=False)
    mesh=Meshes(verts=[r.verts],faces=[r.faces],textures=texture)
    rot,trans=look_at_view_transform(eye=eye,at=at)
    camera=FoVPerspectiveCameras(device=device,R=rot,T=trans,fov=r.vertical_fov,degrees=True,znear=.01,zfar=100000.)
    fragments=r.renderer.rasterizer(mesh,cameras=camera)
    uvfaces=r.verts_uvs[r.faces_uvs]
    uv=interpolate_face_attributes(fragments.pix_to_face,fragments.bary_coords,uvfaces)
    regions=visible_regions(fragments.pix_to_face,r.face_slots,r.material_mapping['editable_ue_slots'])
    # Analytic derivative of perspective-correct UVs, not finite differences
    # across chart seams. This estimates proxy screen footprints, not UE LOD.
    screen=camera.transform_points_screen(r.verts[None],image_size=[r.image_size])[0,:,:2]
    z=camera.get_world_to_view_transform().transform_points(r.verts[None])[0,:,2]
    tri=screen[r.faces];tri_z=z[r.faces];p0,p1,p2=tri.unbind(1)
    det=(p1[:,0]-p0[:,0])*(p2[:,1]-p0[:,1])-(p2[:,0]-p0[:,0])*(p1[:,1]-p0[:,1])
    safe=torch.where(det.abs()>1e-12,det,torch.ones_like(det))
    dx1=(p2[:,1]-p0[:,1])/safe;dx2=-(p1[:,1]-p0[:,1])/safe
    dy1=-(p2[:,0]-p0[:,0])/safe;dy2=(p1[:,0]-p0[:,0])/safe
    dlx=torch.stack((-dx1-dx2,dx1,dx2),-1);dly=torch.stack((-dy1-dy2,dy1,dy2),-1)
    invz=1/tri_z.clamp_min(1e-6)
    numerator_x=((dlx*invz)[...,None]*uvfaces).sum(1);numerator_y=((dly*invz)[...,None]*uvfaces).sum(1)
    denominator_x=(dlx*invz).sum(1);denominator_y=(dly*invz).sum(1)
    face=fragments.pix_to_face[...,0];idx=face.clamp_min(0)
    bary=fragments.bary_coords[...,0,:];u=uv[...,0,:]
    q=1/(bary*tri_z[idx]).sum(-1).clamp_min(1e-6)
    dux=(numerator_x[idx]-u*denominator_x[idx][...,None])/q[...,None]
    duy=(numerator_y[idx]-u*denominator_y[idx][...,None])/q[...,None]
    a=dux.square().sum(-1)*512**2;b=(dux*duy).sum(-1)*512**2;c=duy.square().sum(-1)*512**2
    rho2=torch.maximum(a,c).clamp_min(1e-12)
    lod=(.5*torch.log2(rho2)).clamp(0,9)
    discriminant=((a-c).square()+4*b.square()).clamp_min(0).sqrt()
    major=((a+c+discriminant)/2).clamp_min(1e-12).sqrt();minor=((a+c-discriminant)/2).clamp_min(1e-12).sqrt()
    return {'uv':uv,'regions':regions,'lod':lod,'major_footprint':major,'minor_footprint':minor,'face':face,'dux':dux,'duy':duy}

def sample(mips,context,mode):
    uv=context['uv']
    if mode=='baseline_mip0':out=sample_repeat_uv(mips[0],uv)
    elif mode=='linear_filter_mip0':out=linear_to_srgb(sample_repeat_uv(srgb_to_linear(mips[0]),uv))
    elif mode=='footprint_nearest_mip':
        level=(context['lod']+.5).floor().long().clamp(0,len(mips)-1)
        out=torch.zeros((*uv.shape[:-1],3),device=uv.device,dtype=uv.dtype)
        for n in torch.unique(level[context['face']>=0]).tolist():
            values=sample_repeat_uv(mips[n],uv);out=out+values*(level==n)[...,None,None]
    else:raise ValueError(mode)
    out=out[...,0,:].permute(0,3,1,2)
    return out*context['regions']['alpha']
