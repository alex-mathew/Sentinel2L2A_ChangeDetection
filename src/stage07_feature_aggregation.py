from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import RobustScaler

from src.utils import save_stage_arrays_as_tiffs


@dataclass
class FeatureAggregation:
    def run(self, context: dict) -> dict:
        pixel = context["pixel_features"]
        neigh = context["neighborhood_features"]
        tex = context["texture_features"]

        full = np.concatenate([pixel, neigh, tex], axis=-1)
        h, w, c = full.shape
        flat = full.reshape(-1, c)

        nan_mask = np.isnan(flat)
        if np.any(nan_mask):
            col_med = np.nanmedian(flat, axis=0)
            inds = np.where(nan_mask)
            flat[inds] = col_med[inds[1]]

        scaler = RobustScaler()
        flat_scaled = scaler.fit_transform(flat).astype(np.float32)

        names = (
            context["pixel_feature_names"]
            + context["neighborhood_feature_names"]
            + context["texture_feature_names"]
        )

        context["feature_stack"] = flat_scaled.reshape(h, w, c)
        context["feature_names"] = names
        context["feature_scaler"] = scaler
        save_stage_arrays_as_tiffs(context, 7, "feature_aggregation", ("feature_stack",))
        return context
