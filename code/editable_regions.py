"""Verified material masks and shared PRN/attack compositing contract."""
import hashlib
import json
from pathlib import Path

import torch


REGION_POLICY = 'ue_addedcolor_reference_fixed_v1'


def verified_face_slots(obj_path, mapping_path, loaded_faces=None):
    """Read triangular OBJ assignments and verify the rasterizer's face order.

    Reject rather than silently re-triangulate or guess the material order.
    The proof file was generated against the exported UE reference mesh.
    """
    path = Path(obj_path)
    mapping = json.loads(Path(mapping_path).read_text(encoding='utf8'))
    if mapping.get('status') != 'verified' or mapping.get('schema_version') != 1:
        raise ValueError('Material mapping is not verified')
    if hashlib.sha256(path.read_bytes()).hexdigest() != mapping['obj_sha256']:
        raise ValueError('OBJ hash differs from verified material mapping')
    assignments = {m['obj_material']: m for m in mapping['materials']}
    if len(assignments) != len(mapping['materials']):
        raise ValueError('Duplicate OBJ materials in mapping')
    current, vertex_count = None, 0
    slots, triangles, counts = [], [], {}
    for line in path.read_text(encoding='utf8').splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == 'v':
            vertex_count += 1
        elif f[0] == 'usemtl':
            current = ' '.join(f[1:])
        elif f[0] == 'f':
            if len(f) != 4 or current not in assignments:
                raise ValueError('Expected triangles with verified material assignments')
            ids = [int(v.split('/')[0]) for v in f[1:]]
            triangles.append([i - 1 if i > 0 else vertex_count + i for i in ids])
            slots.append(assignments[current]['ue_slot'])
            counts[current] = counts.get(current, 0) + 1
    if len(triangles) != mapping['polygon_count'] or mapping['matched_polygon_count'] != len(triangles):
        raise ValueError('Verified face count mismatch')
    for name, item in assignments.items():
        if counts.get(name, 0) != item['polygon_count']:
            raise ValueError('Material polygon count mismatch')
        if item['editable'] != (item['ue_slot'] in mapping['editable_ue_slots']):
            raise ValueError('Inconsistent editable material mapping')
    triangles = torch.tensor(triangles, dtype=torch.long)
    if loaded_faces is not None and not torch.equal(triangles, loaded_faces.detach().cpu()):
        raise ValueError('Rasterizer face order differs from verified OBJ triangles')
    return torch.tensor(slots, dtype=torch.long), mapping


def visible_regions(pix_to_face, face_slots, editable_slots):
    """Use the nearest visible face, including noneditable occluders, per pixel.

    PyTorch3D packed face IDs include a batch offset. All meshes here share the
    same topology. Hard masks intentionally have no geometry/texture gradient.
    """
    if pix_to_face.ndim != 4 or pix_to_face.shape[-1] != 1:
        raise ValueError('Expected [B,H,W,1] nearest face IDs')
    face_ids = pix_to_face[..., 0]
    if face_slots.numel() == 0 or (face_ids >= face_slots.numel() * face_ids.shape[0]).any():
        raise ValueError('Invalid packed face IDs')
    visible = face_ids >= 0
    slots = face_slots[(face_ids.clamp_min(0) % face_slots.numel()).long()]
    slots = torch.where(visible, slots, -torch.ones_like(slots))
    editable = torch.zeros_like(visible)
    for index in editable_slots:
        editable |= visible & (slots == index)
    return {'alpha': visible[:, None].float(), 'editable_mask': editable[:, None].float(),
            'slot_map': slots[:, None]}


def editable_mask(render_mask, ue_mask):
    if render_mask.shape != ue_mask.shape or render_mask.ndim != 4 or render_mask.shape[1] != 1:
        raise ValueError('Region masks must have matching [B,1,H,W] shapes')
    return ((render_mask > .5) & (ue_mask > .5)).detach()


def restricted_input(raw, reference, region, alpha):
    """Editable RGB from texture; fixed visible noneditable pixels from UE.

    Reference RGB is used only outside the editable region. It is a per-view
    fixed component, not an appearance prediction for a novel scene. Transparent
    refraction/GI changes caused by the edited body are outside this approximation.
    """
    if raw.shape != reference.shape or raw.ndim != 4:
        raise ValueError('Raw/reference RGB must have matching BCHW shapes')
    if region.shape != alpha.shape or region.shape != raw[:, :1].shape:
        raise ValueError('Input mask shape mismatch')
    fixed = torch.where(alpha > .5, reference.detach(), torch.zeros_like(reference))
    return torch.where(region.bool(), raw, fixed)


def compose_editable(prediction, reference, region):
    if prediction.shape != reference.shape or region.shape != prediction[:, :1].shape:
        raise ValueError('Editable composition shape mismatch')
    return torch.where(region.bool(), prediction, reference.detach())


def masked_mae(prediction, target, mask):
    if prediction.shape != target.shape or mask.shape != prediction[:, :1].shape:
        raise ValueError('Masked MAE shape mismatch')
    count = mask.sum() * prediction.shape[1]
    if count.item() <= 0:
        raise ValueError('Empty editable region')
    return torch.where(mask.bool(), (prediction - target).abs(), 0.).sum() / count


def render_editable_scene(renderer, model, texture, sample, device):
    camera = sample['camera_params']
    raw, regions = renderer(texture, camera['eye'][None].to(device),
                            camera['at'][None].to(device), return_regions=True)
    reference = sample['x_ref'][None].to(device)
    region = editable_mask(regions['editable_mask'], sample['mask'][None].to(device))
    inputs = restricted_input(raw, reference, region, regions['alpha'])
    prediction = model(inputs, sample['x_gray'][None].to(device), sample['x_d'][None].to(device))
    return compose_editable(prediction, reference, region), inputs, region, regions
