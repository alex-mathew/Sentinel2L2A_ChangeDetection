from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from src.config import NeighborhoodConfig
from src.utils import save_stage_arrays_as_tiffs


@dataclass
class NeighborhoodFeatures:
    config: NeighborhoodConfig

    @staticmethod
    def _local_variance(img: np.ndarray, size: int) -> np.ndarray:
        mean = uniform_filter(img, size=size, mode="reflect")
        mean_sq = uniform_filter(img * img, size=size, mode="reflect")
        return np.maximum(mean_sq - mean * mean, 0.0)

    def run(self, context: dict) -> dict:
        t1_int = np.mean(context["t1_norm"], axis=-1)
        t2_int = np.mean(context["t2_norm"], axis=-1)
        delta_int = t2_int - t1_int

        feats = []
        names = []

        for sigma in self.config.gaussian_sigmas:
            g_t1 = gaussian_filter(t1_int, sigma=sigma, mode="reflect")
            g_t2 = gaussian_filter(t2_int, sigma=sigma, mode="reflect")
            g_delta = gaussian_filter(delta_int, sigma=sigma, mode="reflect")
            feats.extend([g_t1, g_t2, g_delta])
            names.extend([
                f"gauss_t1_sigma_{sigma}",
                f"gauss_t2_sigma_{sigma}",
                f"gauss_delta_sigma_{sigma}",
            ])

        for w in self.config.variance_windows:
            v_t1 = self._local_variance(t1_int, size=w)
            v_t2 = self._local_variance(t2_int, size=w)
            v_delta = self._local_variance(delta_int, size=w)
            feats.extend([v_t1, v_t2, v_delta])
            names.extend([
                f"var_t1_w_{w}",
                f"var_t2_w_{w}",
                f"var_delta_w_{w}",
            ])

        context["neighborhood_features"] = np.stack(feats, axis=-1).astype(np.float32)
        context["neighborhood_feature_names"] = names
        save_stage_arrays_as_tiffs(context, 5, "neighborhood_features", ("neighborhood_features",))
        return context
