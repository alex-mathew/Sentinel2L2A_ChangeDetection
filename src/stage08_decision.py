from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src.config import DecisionConfig
from src.example_change_detection import compute_change_distance
from src.utils import save_stage_arrays_as_tiffs


@dataclass
class Decision:
    config: DecisionConfig

    def _example_change_detection_mode(self, t1_norm: np.ndarray, t2_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, change_probability = compute_change_distance(t1_norm, t2_norm)
        change_probability = change_probability.astype(np.float32)
        thr = float(np.quantile(change_probability, self.config.threshold_quantile))
        mask = (change_probability >= thr).astype(np.uint8)
        return mask, change_probability

    def _isolation_forest_mode(self, feature_stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w, c = feature_stack.shape
        flat = feature_stack.reshape(-1, c).astype(np.float32)

        if self.config.use_pct_before_isolation_forest:
            retained = float(np.clip(self.config.pct_variance_retained, 0.5, 0.9999))
            pca = PCA(n_components=retained, svd_solver="full")
            flat = pca.fit_transform(flat)

        iforest = IsolationForest(
            contamination=float(self.config.isolation_forest_contamination),
            random_state=self.config.isolation_forest_random_state,
            n_estimators=200,
            n_jobs=-1,
        )
        iforest.fit(flat)
        pred = iforest.predict(flat)
        # Higher score means more anomalous after sign flip.
        score = (-iforest.score_samples(flat)).astype(np.float32)
        mask = (pred == -1).reshape(h, w).astype(np.uint8)
        return mask, score.reshape(h, w)

    def _spatial_refine_mask(self, mask: np.ndarray, score_map: np.ndarray) -> np.ndarray:
        # Lightweight CRF-like refinement: iteratively blend unary score and local smooth prior.
        if score_map.shape != mask.shape:
            return mask

        score = score_map.astype(np.float32)
        s_min = float(np.min(score))
        s_max = float(np.max(score))
        denom = max(s_max - s_min, 1e-6)
        unary = np.clip((score - s_min) / denom, 0.0, 1.0)

        prob = mask.astype(np.float32)
        weight = float(np.clip(self.config.spatial_refine_weight, 0.0, 1.0))
        sigma = float(max(self.config.spatial_refine_sigma, 0.1))
        iters = max(int(self.config.spatial_refine_iterations), 1)

        for _ in range(iters):
            smooth = gaussian_filter(prob, sigma=sigma, mode="reflect")
            prob = (1.0 - weight) * unary + weight * smooth

        return (prob >= 0.5).astype(np.uint8)

    def run(self, context: dict) -> dict:
        mode = self.config.mode

        if mode == "example_change_detection":
            mask, score_map = self._example_change_detection_mode(context["t1_norm"], context["t2_norm"])
        elif mode == "isolation_forest":
            mask, score_map = self._isolation_forest_mode(context["feature_stack"])
        else:
            raise ValueError(
                f"Unsupported decision mode: {mode}. Supported modes are 'example_change_detection' and 'isolation_forest'."
            )

        if self.config.spatial_refine:
            mask = self._spatial_refine_mask(mask, score_map)

        context["raw_change_mask"] = mask
        context["decision_score_map"] = score_map.astype(np.float32)
        save_stage_arrays_as_tiffs(context, 8, "decision", ("raw_change_mask",))
        return context
