from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from skimage.measure import label, regionprops
from skimage.morphology import closing, disk, opening

from src.config import PostprocessConfig
from src.utils import save_stage_arrays_as_tiffs


@dataclass
class Postprocess:
    config: PostprocessConfig

    @staticmethod
    def _hard_clip_border(mask: np.ndarray, clip_px: int) -> np.ndarray:
        b = max(int(clip_px), 0)
        if b <= 0:
            return mask
        h, w = mask.shape
        b_h = min(b, h)
        b_w = min(b, w)
        out = mask.copy()
        out[:b_h, :] = False
        out[h - b_h :, :] = False
        out[:, :b_w] = False
        out[:, w - b_w :] = False
        return out

    @staticmethod
    def _border_band_mask(shape: tuple[int, int], buffer_px: int) -> np.ndarray:
        h, w = shape
        b = max(int(buffer_px), 0)
        band = np.zeros((h, w), dtype=bool)
        t = min(b + 1, h)
        l = min(b + 1, w)
        band[:t, :] = True
        band[h - t :, :] = True
        band[:, :l] = True
        band[:, w - l :] = True
        return band

    @staticmethod
    def _touches_border(bbox: tuple[int, int, int, int], shape: tuple[int, int], buffer_px: int) -> bool:
        min_row, min_col, max_row, max_col = bbox
        h, w = shape
        b = max(int(buffer_px), 0)
        return min_row <= b or min_col <= b or max_row >= (h - b) or max_col >= (w - b)

    def _is_linear_border_region(self, region, border_contact_pixels: int) -> bool:
        min_row, min_col, max_row, max_col = region.bbox
        height = max(max_row - min_row, 1)
        width = max(max_col - min_col, 1)
        short_side = max(min(height, width), 1)
        long_side = max(height, width)

        aspect_ratio = float(long_side) / float(short_side)
        bbox_area = float(height * width)
        fill_ratio = float(region.area) / max(bbox_area, 1.0)

        return (
            short_side <= int(self.config.border_linear_max_thickness_pixels)
            and
            long_side >= int(self.config.border_linear_min_span_pixels)
            and border_contact_pixels >= int(self.config.border_linear_min_contact_pixels)
            and aspect_ratio >= float(self.config.border_linear_min_aspect_ratio)
            and fill_ratio <= float(self.config.border_linear_max_fill_ratio)
        )

    def _filter_border_components(self, mask: np.ndarray) -> np.ndarray:
        labels = label(mask)
        regions = regionprops(labels)
        keep = np.zeros(int(labels.max()) + 1, dtype=bool)
        border_band = self._border_band_mask(mask.shape, self.config.border_buffer_pixels)

        for region in regions:
            touches = self._touches_border(region.bbox, mask.shape, self.config.border_buffer_pixels)
            if not touches:
                keep[int(region.label)] = True
                continue

            if self.config.border_remove_linear_only:
                region_mask = labels == int(region.label)
                border_contact_pixels = int(np.count_nonzero(region_mask & border_band))
                keep[int(region.label)] = not self._is_linear_border_region(region, border_contact_pixels)
            else:
                keep[int(region.label)] = False

        return keep[labels]

    @staticmethod
    def _write_single_band(path, arr: np.ndarray, base_profile: dict, dtype: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        profile = base_profile.copy()
        profile.update(count=1, dtype=dtype)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(arr, 1)

    def run(self, context: dict) -> dict:
        mask = context["raw_change_mask"].astype(bool)

        cleaned = opening(mask, footprint=disk(self.config.opening_radius))
        cleaned = closing(cleaned, footprint=disk(self.config.closing_radius))
        cleaned = self._hard_clip_border(cleaned, self.config.border_hard_clip_pixels)

        if self.config.remove_border_components:
            cleaned = self._filter_border_components(cleaned)

        if self.config.min_object_pixels > 1:
            pre_labels = label(cleaned)
            counts = np.bincount(pre_labels.ravel())
            keep = counts >= int(self.config.min_object_pixels)
            keep[0] = False
            cleaned = keep[pre_labels]

        labels = label(cleaned)
        regions = regionprops(labels)

        components = []
        for r in regions:
            components.append(
                {
                    "label": int(r.label),
                    "pixel_count": int(r.area),
                    "bbox": [int(v) for v in r.bbox],
                    "centroid": [float(v) for v in r.centroid],
                }
            )

        context["clean_change_mask"] = cleaned.astype(np.uint8)
        context["component_labels"] = labels.astype(np.int32)
        context["components"] = components

        out_dir = Path(context["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        profile = context["raster_profile"]

        change_map_path = out_dir / self.config.output_change_map_name
        change_binary_path = out_dir / self.config.output_change_binary_name

        # Georeferenced continuous change intensity and final binary change mask.
        self._write_single_band(change_map_path, context["change_magnitude"].astype(np.float32), profile, "float32")
        self._write_single_band(change_binary_path, context["clean_change_mask"].astype(np.uint8), profile, "uint8")

        context["change_map_path"] = change_map_path
        context["change_binary_path"] = change_binary_path
        save_stage_arrays_as_tiffs(context, 9, "postprocess", ("clean_change_mask", "component_labels"))
        return context
