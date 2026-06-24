from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from scipy.ndimage import gaussian_filter

from src.config import IntraImageNormConfig
from src.utils import save_stage_arrays_as_tiffs


@dataclass
class IntraImageNormalization:
    config: IntraImageNormConfig

    @staticmethod
    def _base_debug(method: str) -> dict:
        return {
            "method": method,
            "applied": False,
            "reason": "",
        }

    @staticmethod
    def _safe_unit_range(image: np.ndarray, eps: float) -> np.ndarray:
        img = image.astype(np.float32)
        max_val = float(np.max(img))
        min_val = float(np.min(img))

        if max_val <= 1.0 and min_val >= 0.0:
            return img

        span = max(max_val - min_val, eps)
        return (img - min_val) / span

    def _robust_unit_range(self, band: np.ndarray) -> np.ndarray:
        band = band.astype(np.float32)
        lo, hi = np.percentile(band, (self.config.lower_percentile, self.config.upper_percentile))
        denom = max(float(hi - lo), self.config.eps)
        return np.clip((band - lo) / denom, 0.0, 1.0)

    def _homomorphic_filter_band(self, band: np.ndarray) -> np.ndarray:
        band = self._robust_unit_range(band)

        log_band = np.log(band + self.config.eps)
        sigma = float(self.config.homomorphic_sigma)
        if cv2 is not None:
            illumination = cv2.GaussianBlur(log_band, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
        else:
            illumination = gaussian_filter(log_band, sigma=sigma, mode="reflect")

        reflectance = log_band - illumination
        return np.exp(reflectance).astype(np.float32)

    def _mad_normalize_band(self, band: np.ndarray) -> tuple[np.ndarray, dict]:
        med = float(np.median(band))
        mad = float(np.median(np.abs(band - med)))
        scale = max(1.4826 * mad, self.config.mad_eps)
        normalized = (band - med) / scale
        normalized = np.clip(normalized, -float(self.config.mad_clip), float(self.config.mad_clip))
        return normalized.astype(np.float32), {"median": med, "mad": mad, "scale": float(scale)}

    def _homomorphic_mad_normalize_rgb(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
        corrected = np.zeros_like(image, dtype=np.float32)
        debug: dict[str, dict[str, float]] = {}

        for idx, name in enumerate(("red", "green", "blue")):
            homo = self._homomorphic_filter_band(image[:, :, idx])
            norm, stats = self._mad_normalize_band(homo)
            corrected[:, :, idx] = norm
            debug[name] = {
                **stats,
                "homo_mean": float(np.mean(homo)),
                "homo_std": float(np.std(homo)),
                "input_lower_percentile": float(self.config.lower_percentile),
                "input_upper_percentile": float(self.config.upper_percentile),
            }

        return corrected, debug

    def _percentile_normalize_rgb(self, image: np.ndarray) -> np.ndarray:
        corrected = np.zeros_like(image, dtype=np.float32)
        for c in range(image.shape[2]):
            band = image[:, :, c]
            p_low, p_high = np.percentile(
                band,
                (self.config.lower_percentile, self.config.upper_percentile),
            )
            denom = max(float(p_high - p_low), self.config.eps)
            corrected[:, :, c] = np.clip((band - p_low) / denom, 0.0, 1.0)
        return corrected

    def _normalize_image(
        self,
        image: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        if self.config.method == "homomorphic_mad":
            corrected, band_stats = self._homomorphic_mad_normalize_rgb(image)
            debug = self._base_debug("homomorphic_mad")
            debug["applied"] = True
            debug["reason"] = "homomorphic_filter_plus_mad_normalization"
            debug["input_scaling"] = "robust_percentile_unit_range"
            debug["homomorphic_sigma"] = float(self.config.homomorphic_sigma)
            debug["mad_clip"] = float(self.config.mad_clip)
            debug["band_stats"] = band_stats
            return image.astype(np.float32), corrected, debug

        img = self._safe_unit_range(image, self.config.eps)
        corrected = self._percentile_normalize_rgb(img)
        debug = self._base_debug("simple_percentile")
        debug["applied"] = True
        debug["reason"] = "percentile_only"
        return image.astype(np.float32), corrected, debug

    def run(self, context: dict) -> dict:
        t1_pre, t1_corr, t1_debug = self._normalize_image(context["t1_rgb"])
        t2_pre, t2_corr, t2_debug = self._normalize_image(context["t2_rgb"])

        context["t1_intra_input"] = t1_pre
        context["t2_intra_input"] = t2_pre
        context["t1_intra_norm"] = t1_corr
        context["t2_intra_norm"] = t2_corr
        context["t1_intra_debug"] = t1_debug
        context["t2_intra_debug"] = t2_debug
        save_stage_arrays_as_tiffs(
            context,
            2,
            "intra_image_normalization",
            ("t1_intra_input", "t2_intra_input", "t1_intra_norm", "t2_intra_norm"),
        )
        return context
