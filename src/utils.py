from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
from rasterio.transform import Affine


def _prepare_tiff_array(arr: np.ndarray) -> tuple[np.ndarray, str]:
    data = np.asarray(arr)

    if data.ndim == 2:
        data = data[np.newaxis, ...]
    elif data.ndim == 3:
        # Internal arrays are stored as HxWxC; GeoTIFF writing expects CxHxW.
        data = np.transpose(data, (2, 0, 1))
    else:
        raise ValueError(f"Unsupported ndarray dimensions for TIFF export: {data.ndim}")

    if data.dtype == np.bool_:
        data = data.astype(np.uint8)

    if data.dtype not in {
        np.uint8,
        np.uint16,
        np.int16,
        np.uint32,
        np.int32,
        np.float32,
        np.float64,
    }:
        data = data.astype(np.float32)

    return data, str(data.dtype)


def write_array_geotiff(path: Path, arr: np.ndarray, base_profile: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data, dtype = _prepare_tiff_array(arr)
    count, height, width = data.shape

    profile = base_profile.copy()
    profile.update(
        driver="GTiff",
        count=count,
        height=height,
        width=width,
        dtype=dtype,
        compress="lzw",
    )

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)

    return path


def save_stage_arrays_as_tiffs(
    context: dict,
    stage_index: int,
    stage_name: str,
    keys: tuple[str, ...],
) -> dict[str, str]:
    profile = context.get("raster_profile")
    output_dir = context.get("output_dir")

    if profile is None or output_dir is None:
        return {}

    stage_dir = Path(output_dir) / "stage_tiffs" / f"stage_{stage_index:02d}_{stage_name}"
    saved: dict[str, str] = {}

    for key in keys:
        value = context.get(key)
        if not isinstance(value, np.ndarray):
            continue

        out_path = stage_dir / f"{key}.tif"
        write_array_geotiff(out_path, value, profile)
        saved[key] = str(out_path)

    if saved:
        exports = context.setdefault("stage_tiff_exports", {})
        exports[f"stage_{stage_index:02d}_{stage_name}"] = saved

    return saved


def list_raster_files(folder: Path) -> list[Path]:
    exts = {".tif", ".tiff", ".jp2"}
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]
    return sorted(files)


def _pick_band_file(files: Iterable[Path], keywords: tuple[str, ...], band_name: str) -> Path:
    lowered = [(p, p.name.lower()) for p in files]
    for path, name in lowered:
        if any(k in name for k in keywords):
            return path

    raise FileNotFoundError(
        f"Could not find {band_name} band file using keywords {keywords}. "
        "Ensure filenames include Sentinel-2 style tags (e.g., B04/B03/B02) or semantic names."
    )


def discover_rgb_files(
    folder: Path,
    red_keywords: tuple[str, ...],
    green_keywords: tuple[str, ...],
    blue_keywords: tuple[str, ...],
) -> dict[str, Path]:
    files = list_raster_files(folder)
    if not files:
        raise FileNotFoundError(f"No raster files found in folder: {folder}")

    red_path = _pick_band_file(files, red_keywords, "red")
    green_path = _pick_band_file(files, green_keywords, "green")
    blue_path = _pick_band_file(files, blue_keywords, "blue")

    if len({red_path, green_path, blue_path}) < 3:
        raise ValueError("Band file discovery picked duplicate files. Use clearer band naming.")

    return {"red": red_path, "green": green_path, "blue": blue_path}


def read_single_band(path: Path) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        band = src.read(1).astype(np.float32)
        profile = src.profile.copy()
    return band, profile


def validate_compatibility(profiles: list[dict], names: list[str]) -> None:
    base = profiles[0]
    for idx, profile in enumerate(profiles[1:], start=1):
        if profile["width"] != base["width"] or profile["height"] != base["height"]:
            raise ValueError(f"Raster size mismatch: {names[0]} vs {names[idx]}")
        if profile.get("crs") != base.get("crs"):
            raise ValueError(f"CRS mismatch: {names[0]} vs {names[idx]}")
        if profile.get("transform") != base.get("transform"):
            raise ValueError(f"Affine transform mismatch: {names[0]} vs {names[idx]}")


def stack_rgb(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    return np.stack([red, green, blue], axis=-1).astype(np.float32)


def estimate_pixel_area_m2(transform: Affine) -> float:
    return float(abs(transform.a * transform.e - transform.b * transform.d))


def stretch01(arr: np.ndarray, p_low: float = 2, p_high: float = 98) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    lo = np.percentile(a, p_low)
    hi = np.percentile(a, p_high)
    denom = max(float(hi - lo), 1e-6)
    return np.clip((a - lo) / denom, 0.0, 1.0)


def rgb_for_display(rgb: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for i in range(3):
        out[..., i] = stretch01(rgb[..., i])
    return out


def show_feature_grid(
    feature_stack: np.ndarray,
    names: list[str],
    max_cols: int = 4,
    max_items: int = 8,
    cmap: str = "viridis",
) -> None:
    import matplotlib.pyplot as plt

    n = min(feature_stack.shape[-1], max_items)
    cols = min(max_cols, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for i in range(len(axes)):
        ax = axes[i]
        if i < n:
            img = feature_stack[..., i]
            im = ax.imshow(img, cmap=cmap)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis("off")
    plt.show()


