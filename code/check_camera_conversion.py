import os
import json
import math
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from pytorch3d.io import load_obj
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    RasterizationSettings,
    MeshRasterizer,
    FoVPerspectiveCameras,
    look_at_view_transform,
)

UE_TO_P3D = torch.tensor(
    [
        [0.0, -1.0, 0.0],
        [0.0,  0.0, 1.0],
        [1.0,  0.0, 0.0],
    ],
    dtype=torch.float32
)


def ue_to_p3d_points(x):
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=torch.float32)
    x = x.float()
    if x.ndim == 1:
        return UE_TO_P3D @ x
    return x @ UE_TO_P3D.T


def build_orbit_candidates_from_json(cam_info, at_x_list, at_z_list):
    dist = float(cam_info["camera_distance"])
    azim_deg = float(cam_info["camera_azimuth"])
    elev_deg = float(cam_info["camera_elevation"])

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)

    ce = math.cos(el)
    se = math.sin(el)
    ca = math.cos(az)
    sa = math.sin(az)

    rel_modes = [
        ("orbit_std",     torch.tensor([ dist * ce * ca,  dist * ce * sa,  dist * se], dtype=torch.float32)),
        ("orbit_flip_y",  torch.tensor([ dist * ce * ca, -dist * ce * sa,  dist * se], dtype=torch.float32)),
        ("orbit_flip_x",  torch.tensor([-dist * ce * ca,  dist * ce * sa,  dist * se], dtype=torch.float32)),
        ("orbit_flip_xy", torch.tensor([-dist * ce * ca, -dist * ce * sa,  dist * se], dtype=torch.float32)),
    ]

    candidates = []
    for mode_name, rel_eye_ue in rel_modes:
        for at_x in at_x_list:
            for at_z in at_z_list:
                at_ue = torch.tensor([float(at_x), 0.0, float(at_z)], dtype=torch.float32)
                eye_ue = at_ue + rel_eye_ue

                eye_p3d = ue_to_p3d_points(eye_ue).unsqueeze(0)
                at_p3d = ue_to_p3d_points(at_ue).unsqueeze(0)
                up_p3d = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)

                candidates.append({
                    "tag": mode_name,
                    "eye_p3d": eye_p3d,
                    "at_p3d": at_p3d,
                    "up_p3d": up_p3d,
                    "at_x_ue": float(at_x),
                    "at_z_ue": float(at_z),
                })
    return candidates


class PoseMaskRenderer(torch.nn.Module):
    def __init__(self, obj_path, device, image_size=(180, 320)):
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

    def rotate_mesh_y(self, verts, yaw_deg):
        yaw = math.radians(float(yaw_deg))
        c = math.cos(yaw)
        s = math.sin(yaw)
        R = torch.tensor(
            [
                [ c, 0.0, s],
                [0.0, 1.0, 0.0],
                [-s, 0.0, c],
            ],
            dtype=torch.float32,
            device=verts.device
        )
        return verts @ R.T

    def forward(self, eye, at=None, up=None, fov=60.0, mesh_scale=1.0, mesh_yaw_deg=0.0):
        batch_size = eye.shape[0]

        if at is None:
            at = torch.zeros((batch_size, 3), dtype=torch.float32, device=self.device)
        if up is None:
            up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=self.device).expand(batch_size, -1)

        eye = eye.to(self.device).float()
        at = at.to(self.device).float()
        up = up.to(self.device).float()

        verts = self.base_verts * float(mesh_scale)
        verts = self.rotate_mesh_y(verts, mesh_yaw_deg)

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
        mask = (fragments.pix_to_face[..., 0] >= 0).float().unsqueeze(1)
        vis = mask.repeat(1, 3, 1, 1) * 0.85
        return vis, mask


def load_rgb_cpu(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = torch.from_numpy(img).float() / 255.0
    img = img.permute(2, 0, 1).unsqueeze(0)
    return img


def load_mask_cpu(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = (mask.astype(np.float32) / 255.0)
    mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)
    return mask


def bbox_from_mask(mask_2d):
    ys, xs = torch.where(mask_2d > 0.5)
    if len(xs) == 0:
        return None
    x1, x2 = xs.min().item(), xs.max().item()
    y1, y2 = ys.min().item(), ys.max().item()
    return x1, y1, x2, y2


def compute_metrics(pred_mask, gt_mask):
    pred = (pred_mask > 0.5).float()
    gt = (gt_mask > 0.5).float()

    inter = (pred * gt).sum().item()
    union = ((pred + gt) > 0).float().sum().item()
    iou = inter / (union + 1e-8)

    pred_bbox = bbox_from_mask(pred[0, 0].cpu())
    gt_bbox = bbox_from_mask(gt[0, 0].cpu())

    if pred_bbox is None or gt_bbox is None:
        return {
            "iou": 0.0,
            "center_err_px": 1e9,
            "scale_err": 1e9,
            "pred_bbox": pred_bbox,
            "gt_bbox": gt_bbox
        }

    px1, py1, px2, py2 = pred_bbox
    gx1, gy1, gx2, gy2 = gt_bbox

    pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
    gcx, gcy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0

    center_err = math.sqrt((pcx - gcx) ** 2 + (pcy - gcy) ** 2)

    pw, ph = (px2 - px1 + 1), (py2 - py1 + 1)
    gw, gh = (gx2 - gx1 + 1), (gy2 - gy1 + 1)

    scale_err = max(abs(pw - gw) / (gw + 1e-8), abs(ph - gh) / (gh + 1e-8))

    return {
        "iou": iou,
        "center_err_px": center_err,
        "scale_err": scale_err,
        "pred_bbox": pred_bbox,
        "gt_bbox": gt_bbox
    }


def draw_edges_on_ref(x_ref_cpu, gt_mask_cpu, pred_mask_cpu):
    ref = (x_ref_cpu[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    gt = (gt_mask_cpu[0, 0].numpy() > 0.5).astype(np.uint8) * 255
    pred = (pred_mask_cpu[0, 0].numpy() > 0.5).astype(np.uint8) * 255

    gt_edge = cv2.Canny(gt, 50, 150)
    pred_edge = cv2.Canny(pred, 50, 150)

    overlay = ref.copy()
    overlay[gt_edge > 0] = [255, 0, 0]
    overlay[pred_edge > 0] = [0, 255, 0]
    return overlay


def warp_mask_np(mask_np, angle_deg=0.0, scale=1.0, tx=0.0, ty=0.0):
    h, w = mask_np.shape
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    warped = cv2.warpAffine(
        mask_np.astype(np.float32),
        M,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    return warped


def warp_vis_np(vis_np, angle_deg=0.0, scale=1.0, tx=0.0, ty=0.0):
    h, w, c = vis_np.shape
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    warped = cv2.warpAffine(
        vis_np.astype(np.float32),
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    return warped


def np_mask_to_torch(mask_np):
    return torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float()


def refine_2d_alignment(vis_torch, mask_torch, gt_mask_torch):
    vis_np = vis_torch[0].permute(1, 2, 0).cpu().numpy()
    mask_np = mask_torch[0, 0].cpu().numpy()

    best = None
    best_vis = None
    best_mask = None

    angle_list = [-6, -4, -2, 0, 2, 4, 6]
    scale_list = [0.97, 0.985, 1.00, 1.015, 1.03]
    shift_list = [-6, -3, 0, 3, 6]

    for angle in angle_list:
        for scale in scale_list:
            for tx in shift_list:
                for ty in shift_list:
                    warped_mask_np = warp_mask_np(mask_np, angle_deg=angle, scale=scale, tx=tx, ty=ty)
                    warped_mask_t = np_mask_to_torch(warped_mask_np)

                    metrics = compute_metrics(warped_mask_t, gt_mask_torch)
                    result = {
                        "angle_deg_2d": angle,
                        "scale_2d": scale,
                        "tx_2d": tx,
                        "ty_2d": ty,
                        **metrics
                    }

                    if best is None:
                        best = result
                        best_mask = warped_mask_t
                        best_vis = torch.from_numpy(
                            warp_vis_np(vis_np, angle_deg=angle, scale=scale, tx=tx, ty=ty)
                        ).permute(2, 0, 1).unsqueeze(0).float()
                    else:
                        cur = result
                        bst = best

                        better = False
                        if cur["iou"] > bst["iou"] + 1e-6:
                            better = True
                        elif abs(cur["iou"] - bst["iou"]) < 1e-6:
                            if cur["center_err_px"] < bst["center_err_px"]:
                                better = True
                            elif abs(cur["center_err_px"] - bst["center_err_px"]) < 1e-6:
                                if cur["scale_err"] < bst["scale_err"]:
                                    better = True

                        if better:
                            best = result
                            best_mask = warped_mask_t
                            best_vis = torch.from_numpy(
                                warp_vis_np(vis_np, angle_deg=angle, scale=scale, tx=tx, ty=ty)
                            ).permute(2, 0, 1).unsqueeze(0).float()

    return best_vis, best_mask, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idx", type=int, default=666)
    parser.add_argument("--movie_dir", type=str, default="./MovieRenders")
    parser.add_argument("--obj_path", type=str, default="./Truck/Truck.obj")
    parser.add_argument("--out_dir", type=str, default="./camera_check_outputs")

    parser.add_argument("--search_h", type=int, default=180)
    parser.add_argument("--search_w", type=int, default=320)
    parser.add_argument("--final_h", type=int, default=360)
    parser.add_argument("--final_w", type=int, default=640)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    idx_str = f"{args.idx:04d}"
    group_dir = os.path.join(args.movie_dir, idx_str)

    json_path = os.path.join(group_dir, f"LS_TruckRendering_{idx_str}.json")
    ref_path = os.path.join(group_dir, f"LS_TruckRendering.rgb.{idx_str}.png")
    mask_path = os.path.join(group_dir, f"LS_TruckRendering.Mask.{idx_str}.jpeg")

    with open(json_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    device = torch.device("cpu")
    print(f"当前设备: {device}")

    x_ref_full_cpu = load_rgb_cpu(ref_path)
    gt_mask_full_cpu = load_mask_cpu(mask_path)

    gt_mask_search_cpu = F.interpolate(
        gt_mask_full_cpu,
        size=(args.search_h, args.search_w),
        mode="nearest"
    )

    # 先固定在你当前最优模式附近精搜
    best_tag = "orbit_flip_x"
    at_x_list = [-20, -10, 0, 10, 20]
    at_z_list = [80, 90, 100, 110, 120]
    fov_list = [48.0, 49.0, 50.0, 51.0, 52.0]
    scale_list = [106.0, 108.0, 110.0, 112.0, 114.0]
    mesh_yaw_list = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]

    candidates = [c for c in build_orbit_candidates_from_json(info, at_x_list, at_z_list) if c["tag"] == best_tag]

    print("\n开始 3D 局部精搜 ...")
    renderer_search = PoseMaskRenderer(
        obj_path=args.obj_path,
        device=device,
        image_size=(args.search_h, args.search_w)
    )

    best = None

    with torch.no_grad():
        for cand in candidates:
            eye = cand["eye_p3d"].to(device)
            at = cand["at_p3d"].to(device)
            up = cand["up_p3d"].to(device)

            for mesh_scale in scale_list:
                for fov in fov_list:
                    for mesh_yaw_deg in mesh_yaw_list:
                        vis, pred_mask = renderer_search(
                            eye=eye,
                            at=at,
                            up=up,
                            fov=fov,
                            mesh_scale=mesh_scale,
                            mesh_yaw_deg=mesh_yaw_deg
                        )

                        metrics = compute_metrics(pred_mask, gt_mask_search_cpu)

                        result = {
                            "tag": cand["tag"],
                            "at_x_ue": cand["at_x_ue"],
                            "at_z_ue": cand["at_z_ue"],
                            "fov": fov,
                            "mesh_scale": mesh_scale,
                            "mesh_yaw_deg": mesh_yaw_deg,
                            **metrics
                        }

                        if best is None:
                            best = result
                        else:
                            cur = result
                            bst = best

                            better = False
                            if cur["iou"] > bst["iou"] + 1e-6:
                                better = True
                            elif abs(cur["iou"] - bst["iou"]) < 1e-6:
                                if cur["center_err_px"] < bst["center_err_px"]:
                                    better = True
                                elif abs(cur["center_err_px"] - bst["center_err_px"]) < 1e-6:
                                    if cur["scale_err"] < bst["scale_err"]:
                                        better = True

                            if better:
                                best = result

    print("\n========== 3D 局部精搜最优结果 ==========")
    print(json.dumps(best, indent=2, ensure_ascii=False))

    best_candidates = [
        c for c in build_orbit_candidates_from_json(
            info,
            [best["at_x_ue"]],
            [best["at_z_ue"]]
        ) if c["tag"] == best["tag"]
    ]
    best_cand = best_candidates[0]

    renderer_final = PoseMaskRenderer(
        obj_path=args.obj_path,
        device=device,
        image_size=(args.final_h, args.final_w)
    )

    gt_mask_final_cpu = F.interpolate(
        gt_mask_full_cpu,
        size=(args.final_h, args.final_w),
        mode="nearest"
    )

    with torch.no_grad():
        vis_final, pred_mask_final = renderer_final(
            eye=best_cand["eye_p3d"].to(device),
            at=best_cand["at_p3d"].to(device),
            up=best_cand["up_p3d"].to(device),
            fov=best["fov"],
            mesh_scale=best["mesh_scale"],
            mesh_yaw_deg=best["mesh_yaw_deg"]
        )
        final_metrics_3d = compute_metrics(pred_mask_final, gt_mask_final_cpu)

    print("\n========== 3D 渲染结果 ==========")
    result_3d = {
        "tag": best["tag"],
        "at_x_ue": best["at_x_ue"],
        "at_z_ue": best["at_z_ue"],
        "fov": best["fov"],
        "mesh_scale": best["mesh_scale"],
        "mesh_yaw_deg": best["mesh_yaw_deg"],
        **final_metrics_3d
    }
    print(json.dumps(result_3d, indent=2, ensure_ascii=False))

    print("\n开始 2D 微调 ...")
    vis_aligned, mask_aligned, result_2d = refine_2d_alignment(
        vis_final,
        pred_mask_final,
        gt_mask_final_cpu
    )

    print("\n========== 2D 微调结果 ==========")
    print(json.dumps(result_2d, indent=2, ensure_ascii=False))

    final_result = {
        "3d_result": result_3d,
        "2d_refine": result_2d
    }

    x_ref_final_cpu = F.interpolate(
        x_ref_full_cpu,
        size=(args.final_h, args.final_w),
        mode="bilinear",
        align_corners=False
    )

    overlay = draw_edges_on_ref(
        x_ref_final_cpu,
        gt_mask_final_cpu,
        mask_aligned
    )
    overlay_t = torch.from_numpy(overlay).float().permute(2, 0, 1).unsqueeze(0) / 255.0

    panel = torch.cat([
        x_ref_final_cpu,
        vis_final,
        vis_aligned,
        gt_mask_final_cpu.repeat(1, 3, 1, 1),
        mask_aligned.repeat(1, 3, 1, 1),
        overlay_t
    ], dim=3)

    save_path = os.path.join(args.out_dir, f"camera_check_fine_{idx_str}.png")
    txt_path = os.path.join(args.out_dir, f"camera_check_fine_{idx_str}.txt")

    save_image(panel, save_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(final_result, indent=2, ensure_ascii=False))

    print(f"\n可视化结果已保存: {save_path}")
    print(f"数值结果已保存: {txt_path}")


if __name__ == "__main__":
    main()