import math
import torch

# UE5 -> PyTorch3D 坐标变换
# UE:  +X forward, +Y right, +Z up
# P3D: +X left,    +Y up,    +Z forward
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
    """
    直接用:
        camera_distance
        camera_azimuth
        camera_elevation
    构造围绕 truck 的 orbit camera

    这里不再依赖 camera_rotation。
    """

    dist = float(cam_info["camera_distance"])
    azim_deg = float(cam_info["camera_azimuth"])
    elev_deg = float(cam_info["camera_elevation"])

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)

    ce = math.cos(el)
    se = math.sin(el)
    ca = math.cos(az)
    sa = math.sin(az)

    # 由于数据导出时 azimuth 定义可能有符号差异，
    # 这里一次性检查 4 种常见 orbit 方向
    rel_modes = [
        ("orbit_std",      torch.tensor([ dist * ce * ca,  dist * ce * sa,  dist * se], dtype=torch.float32)),
        ("orbit_flip_y",   torch.tensor([ dist * ce * ca, -dist * ce * sa,  dist * se], dtype=torch.float32)),
        ("orbit_flip_x",   torch.tensor([-dist * ce * ca,  dist * ce * sa,  dist * se], dtype=torch.float32)),
        ("orbit_flip_xy",  torch.tensor([-dist * ce * ca, -dist * ce * sa,  dist * se], dtype=torch.float32)),
    ]

    candidates = []
    for mode_name, rel_eye_ue in rel_modes:
        for at_x in at_x_list:
            for at_z in at_z_list:
                # 这里假设 truck 的“被观察中心”在模型原点附近，
                # 但允许有一个小偏移（解决 OBJ pivot 和 UE 轨道中心不重合）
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