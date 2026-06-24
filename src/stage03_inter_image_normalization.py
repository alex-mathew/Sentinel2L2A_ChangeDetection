from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import InterImageNormConfig
from src.utils import save_stage_arrays_as_tiffs


@dataclass
class InterImageNormalization:
    config: InterImageNormConfig

    @staticmethod
    def _mad(arr: np.ndarray) -> float:
        median = np.median(arr)
        return float(np.median(np.abs(arr - median)))

    def _align_to_reference(self, reference: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
        moving_aligned = np.empty_like(moving, dtype=np.float32)
        align_stats: dict[str, dict[str, float]] = {}

        for i, name in enumerate(("red", "green", "blue")):
            ref_band = reference[..., i]
            mov_band = moving[..., i]

            ref_med = float(np.median(ref_band))
            mov_med = float(np.median(mov_band))
            ref_mad = max(self._mad(ref_band), self.config.eps)
            mov_mad = max(self._mad(mov_band), self.config.eps)

            scale = float(ref_mad / mov_mad)
            moving_aligned[..., i] = ((mov_band - mov_med) * scale + ref_med).astype(np.float32)

            align_stats[name] = {
                "reference_median": ref_med,
                "reference_mad": float(ref_mad),
                "moving_median": mov_med,
                "moving_mad": float(mov_mad),
                "applied_scale": scale,
            }

        return moving_aligned, align_stats

    def run(self, context: dict) -> dict:
        t1 = context["t1_intra_norm"].astype(np.float32)
        t2 = context["t2_intra_norm"].astype(np.float32)

        harmonization_debug: dict[str, object] = {
            "method": self.config.method,
            "reference_date": self.config.reference_date,
            "applied": False,
        }

        if self.config.method == "reference_mad_match":
            if self.config.reference_date == "t1":
                t2, align_stats = self._align_to_reference(t1, t2)
            else:
                t1, align_stats = self._align_to_reference(t2, t1)

            harmonization_debug["applied"] = True
            harmonization_debug["band_alignment"] = align_stats

        t1_out = np.empty_like(t1, dtype=np.float32)
        t2_out = np.empty_like(t2, dtype=np.float32)

        robust_stats: dict[str, dict[str, float]] = {}

        for i, name in enumerate(("red", "green", "blue")):
            combined = np.concatenate([t1[..., i].ravel(), t2[..., i].ravel()])
            med = float(np.median(combined))
            mad = max(self._mad(combined), self.config.eps)

            t1_out[..., i] = (t1[..., i] - med) / mad
            t2_out[..., i] = (t2[..., i] - med) / mad

            robust_stats[name] = {"median": med, "mad": float(mad)}

        context["t1_norm"] = t1_out
        context["t2_norm"] = t2_out
        context["cross_image_stats"] = robust_stats
        context["inter_norm_debug"] = harmonization_debug
        save_stage_arrays_as_tiffs(context, 3, "inter_image_normalization", ("t1_norm", "t2_norm"))
        return context
