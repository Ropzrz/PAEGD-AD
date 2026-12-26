"""Dataset reader for the UE5 TACO captures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


class TACODataset(Dataset):
    """Read UE captures stored as one numbered directory per sample.

    The UE project metadata uses logical output names (for example
    ``000_0000_ref.png``), while the delivered folders use pass-prefixed names
    and JPEG files for the auxiliary passes. We therefore resolve the actual
    files from the pass name and sample id, accepting common image suffixes.
    Images are returned as normalized, channel-first float tensors.
    """

    IMAGE_SUFFIXES = (".png", ".jpeg", ".jpg", ".tif", ".tiff", ".bmp")

    def __init__(
        self,
        movie_dir: str | Path = "MovieRenders",
        dtd_raw_dir: str | Path = "images",
        num_samples: int | None = None,
        texture_size: int = 512,
        ue_units_per_obj_unit: float = 120.5,
    ) -> None:
        self.movie_dir = Path(movie_dir).expanduser().resolve()
        self.dtd_raw_dir = Path(dtd_raw_dir).expanduser().resolve()
        self.texture_size = int(texture_size)
        self.ue_units_per_obj_unit = float(ue_units_per_obj_unit)
        if self.texture_size < 1:
            raise ValueError("texture_size must be a positive integer")
        if self.ue_units_per_obj_unit <= 0:
            raise ValueError("ue_units_per_obj_unit must be positive")
        if not self.movie_dir.is_dir():
            raise FileNotFoundError(f"Capture directory does not exist: {self.movie_dir}")
        if not self.dtd_raw_dir.is_dir():
            raise FileNotFoundError(f"Texture directory does not exist: {self.dtd_raw_dir}")

        sample_dirs = sorted(
            (p for p in self.movie_dir.iterdir() if p.is_dir() and p.name.isdigit()),
            key=lambda p: int(p.name),
        )
        if num_samples is not None:
            if num_samples < 1:
                raise ValueError("num_samples must be positive when specified")
            sample_dirs = sample_dirs[:num_samples]
        if not sample_dirs:
            raise FileNotFoundError(f"No numbered sample directories found in {self.movie_dir}")

        self.samples: list[dict[str, Any]] = []
        for sample_dir in sample_dirs:
            sample_id = sample_dir.name
            json_path = sample_dir / f"LS_TruckRendering_{sample_id}.json"
            if not json_path.is_file():
                raise FileNotFoundError(f"Missing sample metadata: {json_path}")
            with json_path.open("r", encoding="utf-8-sig") as stream:
                info = json.load(stream)
            required = (
                "texture_id",
                "camera_distance",
                "camera_azimuth",
                "camera_elevation",
                "camera_position",
                "camera_rotation",
            )
            missing = [key for key in required if key not in info]
            if missing:
                raise ValueError(f"{json_path} is missing fields: {', '.join(missing)}")

            files = {
                key: self._resolve_pass_file(sample_dir, pass_name, sample_id)
                for key, pass_name in (
                    ("x_ref", "rgb"),
                    ("x_gray", "Gray"),
                    ("mask", "Mask"),
                    ("x_d", "Depth"),
                )
            }
            texture_path = self._resolve_texture(str(info["texture_id"]))
            self.samples.append(
                {
                    "sample_id": sample_id,
                    "json_path": json_path,
                    "info": info,
                    "files": files,
                    "texture_path": texture_path,
                }
            )

    @classmethod
    def _resolve_pass_file(cls, sample_dir: Path, pass_name: str, sample_id: str) -> Path:
        stem = f"LS_TruckRendering.{pass_name}.{sample_id}"
        for suffix in cls.IMAGE_SUFFIXES:
            candidate = sample_dir / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
        candidates = sorted(sample_dir.glob(f"{stem}.*"))
        if candidates:
            return candidates[0]
        expected = ", ".join(f"{stem}{s}" for s in cls.IMAGE_SUFFIXES[:3])
        raise FileNotFoundError(f"No image found for pass '{pass_name}' in {sample_dir}. Tried: {expected}")

    def _resolve_texture(self, asset_path: str) -> Path:
        # UE object paths commonly end in "category/name.name".
        normalized = asset_path.replace("\\", "/").rstrip("/")
        object_name = normalized.rsplit("/", 1)[-1].split(".", 1)[0]
        category = normalized.rsplit("/", 2)[-2] if "/" in normalized else ""
        candidates = []
        if category:
            candidates.extend(self.dtd_raw_dir / category / f"{object_name}{ext}" for ext in (".jpg", ".jpeg", ".png"))
        candidates.extend(self.dtd_raw_dir / f"{object_name}{ext}" for ext in (".jpg", ".jpeg", ".png"))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        tried = "\n".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Could not resolve UE texture '{asset_path}'. Checked:\n{tried}")

    @staticmethod
    def _read_rgb(path: Path, size: tuple[int, int] | None = None) -> torch.Tensor:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                if size is not None and image.size != size:
                    image = image.resize(size, Image.Resampling.BILINEAR)
                array = np.array(image, dtype=np.uint8, copy=True)
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Failed to read RGB image: {path}") from exc
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)

    @staticmethod
    def _read_gray(path: Path) -> torch.Tensor:
        try:
            with Image.open(path) as image:
                image = image.convert("L")
                array = np.array(image, dtype=np.uint8, copy=True)
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Failed to read grayscale image: {path}") from exc
        return torch.from_numpy(array).unsqueeze(0).float().div_(255.0)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self.samples)
        if index < 0 or index >= len(self.samples):
            raise IndexError(index)
        sample = self.samples[index]
        info = sample["info"]
        texture = self._read_rgb(sample["texture_path"], (self.texture_size, self.texture_size))
        x_ref = self._read_rgb(sample["files"]["x_ref"])
        x_gray = self._read_rgb(sample["files"]["x_gray"])
        mask = self._read_gray(sample["files"]["mask"])
        x_d = self._read_gray(sample["files"]["x_d"])

        spatial_shapes = {tuple(image.shape[-2:]) for image in (x_ref, x_gray, mask, x_d)}
        if len(spatial_shapes) != 1:
            raise ValueError(
                f"Sample {sample['sample_id']} has mismatched image sizes: {sorted(spatial_shapes)}"
            )

        # Reconstruct the camera relative to the truck actor. UE's saved
        # azimuth/elevation describe the radial camera offset; the saved
        # camera_rotation supplies the exact look direction. Map UE (+X
        # forward, +Y right, +Z up) into PyTorch3D (-Y, +Z, +X) coordinates.
        distance = float(info["camera_distance"])
        azimuth = np.deg2rad(float(info["camera_azimuth"]))
        elevation = np.deg2rad(float(info["camera_elevation"]))
        radial_ue = np.asarray(
            [
                distance * np.cos(elevation) * np.cos(azimuth),
                distance * np.cos(elevation) * np.sin(azimuth),
                distance * np.sin(elevation),
            ],
            dtype=np.float32,
        )
        camera_position = np.asarray(info["camera_position"], dtype=np.float32)
        if camera_position.shape != (3,):
            raise ValueError(f"Sample {sample['sample_id']} camera_position must contain 3 values")
        truck_position = camera_position - radial_ue
        eye_ue = camera_position - truck_position
        pitch_deg, yaw_deg, _roll_deg = map(float, info["camera_rotation"])
        pitch, yaw = np.deg2rad([pitch_deg, yaw_deg])
        forward_ue = np.asarray(
            [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)],
            dtype=np.float32,
        )
        ue_to_p3d = np.asarray(
            [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        # OBJ dimensions are in approximately 1/120.5 UE world units, matching
        # the original project's mesh/camera scale conversion.
        eye = (ue_to_p3d @ eye_ue) / self.ue_units_per_obj_unit
        forward = ue_to_p3d @ forward_ue
        forward /= max(float(np.linalg.norm(forward)), 1e-8)
        camera = {
            "eye": torch.from_numpy(eye.copy()),
            "at": torch.from_numpy((eye + forward).copy()),
        }
        return {
            "sample_id": sample["sample_id"],
            "texture_id": str(info["texture_id"]),
            "position_index": int(info.get("position_index", 0)),
            "texture": texture,
            "x_ref": x_ref,
            "x_gray": x_gray,
            "x_d": x_d,
            "mask": mask,
            "camera_params": camera,
        }
