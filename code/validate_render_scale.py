"""Validate OBJ-to-UE scale against silhouettes from multiple UE captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from dataset import TACODataset
from renderer import DifferentiableRenderer


def bbox(mask: torch.Tensor) -> tuple[int, int, int, int] | None:
    ys, xs = torch.where(mask)
    if xs.numel() == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-dir", type=Path, default=Path("MovieRenders"))
    parser.add_argument("--texture-dir", type=Path, default=Path("images"))
    parser.add_argument("--obj", type=Path, default=Path("Truck/Truck.obj"))
    parser.add_argument("--indices", default="0,500,1000,1500,2000,2500,3000,3500,4000,4500,4999")
    parser.add_argument("--ue-units-per-obj-unit", type=float, default=100.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-dir", type=Path, default=None, help="optional directory for RGB/mask/overlay diagnostics")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    indices = [int(value.strip()) for value in args.indices.split(",") if value.strip()]
    if not indices:
        raise ValueError("--indices must contain at least one sample index")

    dataset = TACODataset(
        movie_dir=args.movie_dir,
        dtd_raw_dir=args.texture_dir,
        ue_units_per_obj_unit=args.ue_units_per_obj_unit,
    )
    renderer = DifferentiableRenderer(
        obj_path=str(args.obj),
        device=device,
        ue_units_per_obj_unit=args.ue_units_per_obj_unit,
    ).to(device)
    renderer.eval()
    # Silhouette coverage is independent of texture appearance and lighting.
    white_texture = torch.ones((1, 3, 512, 512), dtype=torch.float32, device=device)

    records = []
    with torch.inference_mode():
        for index in indices:
            sample = dataset[index]
            eye = sample["camera_params"]["eye"].unsqueeze(0).to(device)
            at = sample["camera_params"]["at"].unsqueeze(0).to(device)
            _rgb, alpha = renderer(white_texture, eye, at, return_alpha=True)
            pred = alpha[0, 0].cpu() > 0.5
            gt = sample["mask"][0].cpu() > 0.5
            if pred.shape != gt.shape:
                raise RuntimeError(f"sample {sample['sample_id']}: render/mask size mismatch {pred.shape} vs {gt.shape}")

            inter = int((pred & gt).sum())
            union = int((pred | gt).sum())
            pred_box, gt_box = bbox(pred), bbox(gt)
            if pred_box is None or gt_box is None:
                raise RuntimeError(f"sample {sample['sample_id']}: empty rendered or reference mask")
            px1, py1, px2, py2 = pred_box
            gx1, gy1, gx2, gy2 = gt_box
            pred_w, pred_h = px2 - px1 + 1, py2 - py1 + 1
            gt_w, gt_h = gx2 - gx1 + 1, gy2 - gy1 + 1
            center_dx = ((px1 + px2) - (gx1 + gx2)) / 2.0
            center_dy = ((py1 + py2) - (gy1 + gy2)) / 2.0
            row = {
                "sample_id": sample["sample_id"],
                "iou": inter / max(union, 1),
                "width_ratio": pred_w / gt_w,
                "height_ratio": pred_h / gt_h,
                "area_ratio": int(pred.sum()) / max(int(gt.sum()), 1),
                "center_dx": center_dx,
                "center_dy": center_dy,
            }
            records.append(row)
            if args.save_dir is not None:
                args.save_dir.mkdir(parents=True, exist_ok=True)
                sample_dir = dataset.samples[index]["json_path"].parent
                sample_id = sample["sample_id"]
                rgb_path = sample_dir / f"LS_TruckRendering.rgb.{sample_id}.png"
                with Image.open(rgb_path) as source_rgb:
                    rgb = source_rgb.convert("RGB")
                gt_image = Image.fromarray((gt.numpy().astype(np.uint8) * 255), mode="L").convert("RGB")
                overlay = np.array(rgb, copy=True)
                gt_np = gt.numpy()
                pred_np = pred.numpy()
                # UE/reference boundary in red; PyTorch3D boundary in green.
                for mask_np, color in ((gt_np, (255, 40, 40)), (pred_np, (40, 255, 40))):
                    edge = mask_np.copy()
                    edge[1:-1, 1:-1] &= ~(
                        mask_np[:-2, 1:-1] & mask_np[2:, 1:-1]
                        & mask_np[1:-1, :-2] & mask_np[1:-1, 2:]
                    )
                    overlay[edge] = color
                overlay_image = Image.fromarray(overlay, mode="RGB")
                panels = [rgb, gt_image, Image.fromarray((pred.numpy().astype(np.uint8) * 255), mode="L").convert("RGB"), overlay_image]
                panel_width, panel_height = rgb.size
                labels = ["UE RGB", "UE mask", "PyTorch3D silhouette", "Overlay: red=UE, green=P3D"]
                canvas = Image.new("RGB", (panel_width * len(panels), panel_height + 36), (25, 25, 25))
                draw = ImageDraw.Draw(canvas)
                for panel_index, (panel, label) in enumerate(zip(panels, labels)):
                    x = panel_index * panel_width
                    canvas.paste(panel, (x, 36))
                    draw.text((x + 8, 8), label, fill="white")
                canvas.save(args.save_dir / f"sample_{sample_id}_alignment.png")
                metadata_path = dataset.samples[index]["json_path"]
                metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
                print(
                    f"  diagnostic_saved={args.save_dir / f'sample_{sample_id}_alignment.png'} "
                    f"position_index={metadata.get('position_index')} "
                    f"camera_distance={metadata.get('camera_distance')} "
                    f"camera_azimuth={metadata.get('camera_azimuth')} "
                    f"camera_elevation={metadata.get('camera_elevation')} "
                    f"camera_position={metadata.get('camera_position')} "
                    f"camera_rotation={metadata.get('camera_rotation')}"
                )
            print(
                f"sample={row['sample_id']} IoU={row['iou']:.4f} "
                f"width_ratio={row['width_ratio']:.4f} height_ratio={row['height_ratio']:.4f} "
                f"area_ratio={row['area_ratio']:.4f} "
                f"center_delta=({center_dx:+.1f},{center_dy:+.1f})px"
            )

    count = len(records)
    print(
        f"SUMMARY samples={count} scale={args.ue_units_per_obj_unit:g} "
        f"mean_IoU={sum(r['iou'] for r in records) / count:.4f} "
        f"mean_width_ratio={sum(r['width_ratio'] for r in records) / count:.4f} "
        f"mean_height_ratio={sum(r['height_ratio'] for r in records) / count:.4f} "
        f"mean_area_ratio={sum(r['area_ratio'] for r in records) / count:.4f} "
        f"mean_center_delta=({sum(abs(r['center_dx']) for r in records) / count:.1f}px,"
        f"{sum(abs(r['center_dy']) for r in records) / count:.1f}px)"
    )


if __name__ == "__main__":
    main()
