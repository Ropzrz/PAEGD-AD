"""Train the TACO Photorealistic Rendering Network (PRN)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import TACODataset
from prn_network import PRN


class Tee:
    """Write progress to both the terminal and a persistent run log."""

    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, value: str) -> None:
        for stream in self.streams:
            stream.write(value)
            stream.flush()

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-dir", type=Path, default=Path("MovieRenders"))
    parser.add_argument("--texture-dir", type=Path, default=Path("images"))
    parser.add_argument("--obj", type=Path, default=Path("Truck/Truck.obj"))
    parser.add_argument(
        "--ue-units-per-obj-unit",
        type=float,
        default=100.0,
        help="calibrated UE world units per OBJ unit (100 for this dataset)",
    )
    parser.add_argument('--uv-mode', choices=['repeat', 'legacy_clamp'], default='repeat')
    parser.add_argument("--output-dir", type=Path, default=Path("prn_weights"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--resume", action="store_true", help="resume from output-dir/latest.pt")
    parser.add_argument("--no-amp", action="store_true", help="disable CUDA mixed precision")
    parser.add_argument("--limit-samples", type=int, default=0, help="optional small debugging subset")
    parser.add_argument("--max-train-batches", type=int, default=0, help="optional debugging limit per epoch")
    parser.add_argument(
        "--max-validation-batches",
        type=int,
        default=0,
        help="optional validation limit, useful only for pipeline checks",
    )
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested, but torch.cuda.is_available() is false")
    return device


def make_texture_split(dataset: TACODataset, output_dir: Path, seed: int) -> tuple[list[int], list[int]]:
    """Create a stable 80/20 split by texture ID to prevent texture leakage."""
    manifest_path = output_dir / "split_by_texture.json"
    dataset_textures = sorted({str(sample["info"]["texture_id"]) for sample in dataset.samples})

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_textures = set(manifest["train_texture_ids"])
        val_textures = set(manifest["validation_texture_ids"])
        manifest_textures = train_textures | val_textures
        unknown = manifest_textures - set(dataset_textures)
        missing = set(dataset_textures) - manifest_textures
        if unknown or missing:
            raise ValueError(
                "Texture split does not match the current dataset. Use a separate output directory "
                "for --limit-samples runs, or remove split_by_texture.json to create a new full-data split. "
                f"missing={sorted(missing)[:5]}, unknown={sorted(unknown)[:5]}"
            )
    else:
        if len(dataset_textures) < 2:
            raise ValueError("At least two distinct texture IDs are required for a train/validation split")
        shuffled = list(dataset_textures)
        random.Random(seed).shuffle(shuffled)
        validation_count = max(1, round(len(shuffled) * 0.2))
        validation_count = min(validation_count, len(shuffled) - 1)
        val_textures = set(shuffled[:validation_count])
        train_textures = set(shuffled[validation_count:])
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "strategy": "texture_id",
                    "train_texture_ids": sorted(train_textures),
                    "validation_texture_ids": sorted(val_textures),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    train_indices = [
        i for i, sample in enumerate(dataset.samples) if str(sample["info"]["texture_id"]) in train_textures
    ]
    val_indices = [
        i for i, sample in enumerate(dataset.samples) if str(sample["info"]["texture_id"]) in val_textures
    ]
    if not train_indices or not val_indices:
        raise ValueError(
            "The saved texture split does not leave both training and validation samples. "
            "Check that MovieRenders and split_by_texture.json belong to the same dataset."
        )
    return train_indices, val_indices


def composited_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Paper-style L1 after compositing the enhanced truck over the reference.

    The paper defines the rendered image as X_adv = X_enh*M + X_ref*(1-M),
    then minimizes the full-image L1 distance to X_ref. Since the background
    is copied from X_ref, this is the masked foreground error averaged over
    all image pixels/channels (rather than normalized by foreground area).
    """
    if prediction.shape != target.shape:
        raise ValueError(f"PRN output/target size mismatch: {prediction.shape} vs {target.shape}")
    if mask.shape[0] != prediction.shape[0] or mask.shape[1] != 1 or mask.shape[-2:] != prediction.shape[-2:]:
        raise ValueError(f"Mask must have shape [B,1,H,W] compatible with PRN output; got {mask.shape}")
    weights = (mask > 0.5).to(dtype=prediction.dtype)
    composited = prediction * weights + target * (1.0 - weights)
    return F.l1_loss(composited, target, reduction="mean")


def save_checkpoint(
    path: Path,
    model: PRN,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    args: argparse.Namespace,
) -> None:
    payload = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": {
            "learning_rate": args.learning_rate,
            "accumulation_steps": args.accumulation_steps,
            "seed": args.seed,
            "ue_units_per_obj_unit": args.ue_units_per_obj_unit,
            "uv_mode": args.uv_mode,
            "region_policy": "whole_truck_legacy",
        },
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def run_epoch(
    *,
    model: PRN,
    renderer: Any,
    loader: DataLoader,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    accumulation_steps: int,
    amp_enabled: bool,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    log_every: int,
    max_batches: int = 0,
) -> tuple[float, int]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    updates = 0
    batch_count = len(loader) if max_batches <= 0 else min(len(loader), max_batches)
    if training:
        optimizer.zero_grad(set_to_none=True)

    for batch_index, batch in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        texture = batch["texture"].to(device, non_blocking=True)
        x_ref = batch["x_ref"].to(device, non_blocking=True)
        x_gray = batch["x_gray"].to(device, non_blocking=True)
        x_d = batch["x_d"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        camera = batch["camera_params"]
        eye = camera["eye"].to(device, non_blocking=True)
        at = camera["at"].to(device, non_blocking=True)

        with torch.no_grad():
            x_raw = renderer(texture, eye, at)

        device_type = device.type
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=amp_enabled):
                prediction = model(x_raw, x_gray, x_d)
                loss = composited_l1(prediction, x_ref, mask)

        if training:
            group_start = (batch_index // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, batch_count - group_start)
            scaler.scale(loss / group_size).backward()
            is_update_step = (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == batch_count
            if is_update_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                updates += 1

        batch_size = x_ref.shape[0]
        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
        if log_every > 0 and (batch_index + 1) % log_every == 0:
            print(
                f"  {'train' if training else 'val'} epoch={epoch} "
                f"batch={batch_index + 1}/{batch_count} loss={float(loss.detach()):.6f}",
                flush=True,
            )

    if total_samples == 0:
        raise RuntimeError("The selected data split yielded no batches")
    return total_loss / total_samples, updates


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.accumulation_steps < 1 or args.workers < 0:
        raise ValueError("epochs and accumulation-steps must be positive; workers cannot be negative")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_file = (args.output_dir / "train.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, log_file)

    dataset = TACODataset(
        movie_dir=args.movie_dir,
        dtd_raw_dir=args.texture_dir,
        num_samples=args.limit_samples or None,
        ue_units_per_obj_unit=args.ue_units_per_obj_unit,
    )
    train_indices, val_indices = make_texture_split(dataset, args.output_dir, args.seed)
    train_set, val_set = Subset(dataset, train_indices), Subset(dataset, val_indices)
    loader_options = {
        "batch_size": 1,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, shuffle=False, **loader_options)

    # Keep PyTorch3D optional for data inspection and PRN-only code import.
    from renderer import DifferentiableRenderer

    if not args.obj.is_file():
        raise FileNotFoundError(f"Truck OBJ does not exist: {args.obj}")
    renderer = DifferentiableRenderer(obj_path=str(args.obj), device=device,
        ue_units_per_obj_unit=args.ue_units_per_obj_unit, uv_mode=args.uv_mode).to(device)
    renderer.eval()
    model = PRN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled)

    latest_path = args.output_dir / "latest.pt"
    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    if args.resume:
        if not latest_path.is_file():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {latest_path}")
        checkpoint = torch.load(latest_path, map_location=device, weights_only=True)
        saved_config = checkpoint.get('config', {})
        if saved_config.get('region_policy', 'whole_truck_legacy') != 'whole_truck_legacy':
            raise ValueError('Region-adapted checkpoints require adapt_prn_regions.py, not whole-truck training')
        if 'uv_mode' not in saved_config:
            raise ValueError('Old checkpoint lacks actual renderer UV configuration; use separate adaptation from weights, not an unverified resume')
        if saved_config['uv_mode'] != args.uv_mode:
            raise ValueError('Checkpoint UV mode differs from requested UV mode')
        saved_scale = checkpoint.get("config", {}).get("ue_units_per_obj_unit")
        if saved_scale is not None and float(saved_scale) != args.ue_units_per_obj_unit:
            raise ValueError(
                f"Checkpoint geometry scale is {saved_scale}, but current scale is "
                f"{args.ue_units_per_obj_unit}; use the original value to resume."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        print(f"Resuming at epoch {start_epoch} from {latest_path}", flush=True)

    print(
        f"device={device} amp={amp_enabled} samples={len(dataset)} "
        f"train={len(train_set)} validation={len(val_set)} "
        f"resolution=1920x1080 fov=90 degrees ue_units_per_obj_unit={renderer.ue_units_per_obj_unit} uv_mode={renderer.uv_mode}",
        flush=True,
    )
    if device.type != "cuda":
        print("Warning: CPU training is suitable for pipeline checks, not full-resolution training.", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        train_loss, update_count = run_epoch(
            model=model,
            renderer=renderer,
            loader=train_loader,
            device=device,
            scaler=scaler,
            accumulation_steps=args.accumulation_steps,
            amp_enabled=amp_enabled,
            optimizer=optimizer,
            epoch=epoch,
            log_every=args.log_every,
            max_batches=args.max_train_batches,
        )
        val_loss, _ = run_epoch(
            model=model,
            renderer=renderer,
            loader=val_loader,
            device=device,
            scaler=scaler,
            accumulation_steps=1,
            amp_enabled=amp_enabled,
            optimizer=None,
            epoch=epoch,
            log_every=args.log_every,
            max_batches=args.max_validation_batches,
        )
        global_step += update_count
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
        save_checkpoint(latest_path, model, optimizer, scaler, epoch, global_step, best_val_loss, args)
        if improved:
            save_checkpoint(args.output_dir / "best.pt", model, optimizer, scaler, epoch, global_step, best_val_loss, args)
        print(
            f"epoch={epoch}/{args.epochs} train_l1={train_loss:.6f} "
            f"val_l1={val_loss:.6f} best_val_l1={best_val_loss:.6f} "
            f"elapsed_min={(time.time() - started) / 60:.1f} checkpoint={latest_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
