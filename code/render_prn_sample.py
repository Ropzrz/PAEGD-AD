"""Render a saved PRN checkpoint against one real capture for visual inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from dataset import TACODataset
from prn_network import PRN
from renderer import DifferentiableRenderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-dir", type=Path, default=Path("MovieRenders"))
    parser.add_argument("--texture-dir", type=Path, default=Path("images"))
    parser.add_argument("--obj", type=Path, default=Path("Truck/Truck.obj"))
    parser.add_argument("--checkpoint", type=Path, default=Path("prn_weights/best.pt"))
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("prn_preview.png"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ue-units-per-obj-unit", type=float, default=120.5)
    return parser.parse_args()


def tensor_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray(np.round(array * 255).astype(np.uint8))


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda:0" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"PRN checkpoint not found: {args.checkpoint}")

    dataset = TACODataset(
        movie_dir=args.movie_dir,
        dtd_raw_dir=args.texture_dir,
        ue_units_per_obj_unit=args.ue_units_per_obj_unit,
    )
    sample = dataset[args.sample_index]
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get('config', {}).get('region_policy') == 'ue_addedcolor_reference_fixed_v1':
        raise ValueError('Use adapt_prn_regions.py reports for region-adapted checkpoints; this preview uses the legacy whole-truck path')
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model = PRN().to(device)
    model.load_state_dict(state_dict)
    model.eval()
    renderer = DifferentiableRenderer(
        obj_path=str(args.obj), device=device,
        ue_units_per_obj_unit=args.ue_units_per_obj_unit,
    ).to(device)
    renderer.eval()

    texture = sample["texture"].unsqueeze(0).to(device)
    camera = sample["camera_params"]
    eye = camera["eye"].unsqueeze(0).to(device)
    at = camera["at"].unsqueeze(0).to(device)
    x_gray = sample["x_gray"].unsqueeze(0).to(device)
    x_d = sample["x_d"].unsqueeze(0).to(device)
    mask = sample["mask"].to(device)
    x_ref = sample["x_ref"].to(device)

    with torch.inference_mode():
        x_raw = renderer(texture, eye, at)[0]
        x_prn = model(x_raw.unsqueeze(0), x_gray, x_d)[0]
        x_composite = x_prn * mask + x_ref * (1.0 - mask)

    panels = [tensor_image(item) for item in (x_raw, x_prn, x_composite, x_ref)]
    width, height = panels[0].size
    label_height = 44
    comparison = Image.new("RGB", (width * len(panels), height + label_height), color=(24, 24, 24))
    draw = ImageDraw.Draw(comparison)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    labels = (
        "1  Raw differentiable render",
        f"2  PRN output (epoch {checkpoint.get('epoch', 'unknown')})",
        "3  Composite on UE scene",
        "4  UE reference",
    )
    for index, panel in enumerate(panels):
        x = index * width
        draw.text((x + 12, 10), labels[index], fill=(255, 255, 255), font=font)
        comparison.paste(panel, (x, label_height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    comparison.save(args.output)
    print(f"Saved sample {sample['sample_id']} preview to {args.output.resolve()}")
    print("Panels: raw differentiable render | PRN output | composited scene | UE reference")


if __name__ == "__main__":
    main()
