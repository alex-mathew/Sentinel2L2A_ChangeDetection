from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.utils import save_stage_arrays_as_tiffs


@dataclass
class PixelFeatures:
    def run(self, context: dict) -> dict:
        t1 = context["t1_norm"]
        t2 = context["t2_norm"]

        eps = 1e-6

        t1_intensity = np.mean(t1, axis=-1)
        t2_intensity = np.mean(t2, axis=-1)

        t1_rg = t1[..., 0] / (t1[..., 1] + eps)
        t1_rb = t1[..., 0] / (t1[..., 2] + eps)
        t1_gb = t1[..., 1] / (t1[..., 2] + eps)

        t2_rg = t2[..., 0] / (t2[..., 1] + eps)
        t2_rb = t2[..., 0] / (t2[..., 2] + eps)
        t2_gb = t2[..., 1] / (t2[..., 2] + eps)

        t1_sum = np.sum(t1, axis=-1) + eps
        t2_sum = np.sum(t2, axis=-1) + eps

        t1_rn = t1[..., 0] / t1_sum
        t1_gn = t1[..., 1] / t1_sum
        t1_bn = t1[..., 2] / t1_sum

        t2_rn = t2[..., 0] / t2_sum
        t2_gn = t2[..., 1] / t2_sum
        t2_bn = t2[..., 2] / t2_sum

        delta_rgb = t2 - t1
        abs_delta_rgb = np.abs(delta_rgb)
        delta_intensity = t2_intensity - t1_intensity

        features = [
            t1[..., 0], t1[..., 1], t1[..., 2],
            t2[..., 0], t2[..., 1], t2[..., 2],
            t1_intensity, t2_intensity,
            t1_rg, t1_rb, t1_gb,
            t2_rg, t2_rb, t2_gb,
            t1_rn, t1_gn, t1_bn,
            t2_rn, t2_gn, t2_bn,
            delta_rgb[..., 0], delta_rgb[..., 1], delta_rgb[..., 2],
            abs_delta_rgb[..., 0], abs_delta_rgb[..., 1], abs_delta_rgb[..., 2],
            delta_intensity,
        ]

        names = [
            "t1_r", "t1_g", "t1_b",
            "t2_r", "t2_g", "t2_b",
            "t1_intensity", "t2_intensity",
            "t1_rg", "t1_rb", "t1_gb",
            "t2_rg", "t2_rb", "t2_gb",
            "t1_rn", "t1_gn", "t1_bn",
            "t2_rn", "t2_gn", "t2_bn",
            "delta_r", "delta_g", "delta_b",
            "abs_delta_r", "abs_delta_g", "abs_delta_b",
            "delta_intensity",
        ]

        context["pixel_features"] = np.stack(features, axis=-1).astype(np.float32)
        context["pixel_feature_names"] = names
        context["change_magnitude"] = np.mean(abs_delta_rgb, axis=-1).astype(np.float32)
        save_stage_arrays_as_tiffs(context, 4, "pixel_features", ("pixel_features", "change_magnitude"))
        return context
