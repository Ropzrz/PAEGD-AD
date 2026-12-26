import math
import torch

# UE5:  left-handed, +X forward, +Y right, +Z up
# P3D:  use a right-handed world convenient for renderer assumptions:
#       +X left, +Y up, +Z forward(to scene)
#
# One practical axis mapping:
#   x_p3d = -y_ue
#   y_p3d =  z_ue
#   z_p3d =  x_ue
#
# Matrix form:
# [x_p3d]   [ 0 -1  0] [x_ue]
# [y_p3d] = [ 0  0  1] [y_ue]
# [z_p3d]   [ 1  0  0] [z_ue]

UE_TO_P3D = torch.tensor(
    [
        [0.0, -1.0, 0.0],
        [0.0,  0.0, 1.0],
        [1.0,  0.0, 0.0],
    ],
    dtype=torch.float32
)


def ue_to_p3d_points(x):
    """
    x: (..., 3)
    """
    if not torch.is_tensor(x):
        x = torch.tensor(x, dtype=torch.float32)
    x = x.float()
    if x.ndim == 1:
        return UE_TO_P3D @ x
    return x @ UE_TO_P3D.T


def ue_rotator_to_forward(pitch_deg, yaw_deg):
    """
    在 UE 中，actor/camera 的 forward 是其局部 +X 轴方向。
    对于 roll=0 的常见相机，forward 可由 pitch/yaw 直接写出：

        X = cos(pitch) * cos(yaw)
        Y = cos(pitch) * sin(yaw)
        Z = sin(pitch)

    返回的是 UE 坐标系下的 forward。
    """
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))

    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    fwd = torch.tensor(
        [cp * cy, cp * sy, sp],
        dtype=torch.float32
    )
    return fwd / torch.norm(fwd)


def build_camera_candidates_from_json(cam_info):
    """
    由于你当前的 JSON 没有 truck 的世界坐标，
    我们利用:
        camera_position
        camera_rotation
        camera_distance
    来反推相机正在看的目标点 target。

    候选 1:
        target = cam_pos + forward * distance
    候选 2:
        target = cam_pos - forward * distance

    然后把 target 平移到原点，得到 PyTorch3D 可直接使用的 eye/at。
    最后由检查脚本用 mask IoU 自动判断哪个符号是对的。
    """
    cam_pos_ue = torch.tensor(cam_info["camera_position"], dtype=torch.float32)

    # 你给出的 JSON 顺序是 [pitch, yaw, roll]
    pitch_deg, yaw_deg, roll_deg = cam_info["camera_rotation"]
    cam_dist = float(cam_info["camera_distance"])

    fwd_ue = ue_rotator_to_forward(pitch_deg, yaw_deg)

    candidates = []
    for sign, tag in [(+1.0, "forward_plus"), (-1.0, "forward_minus")]:
        target_ue = cam_pos_ue + sign * cam_dist * fwd_ue

        # 以 target 为世界原点
        eye_rel_ue = cam_pos_ue - target_ue

        eye_p3d = ue_to_p3d_points(eye_rel_ue).unsqueeze(0)
        at_p3d = torch.zeros_like(eye_p3d)

        # 若相机 roll=0，world up 就足够
        up_p3d = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)

        candidates.append({
            "tag": tag,
            "eye_p3d": eye_p3d,
            "at_p3d": at_p3d,
            "up_p3d": up_p3d,
            "target_ue": target_ue,
            "forward_ue": fwd_ue,
            "pitch_deg": pitch_deg,
            "yaw_deg": yaw_deg,
            "roll_deg": roll_deg,
        })

    return candidates