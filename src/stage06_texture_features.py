from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.config import TextureConfig
from src.utils import save_stage_arrays_as_tiffs


@dataclass
class TextureFeatures:
    config: TextureConfig

    @staticmethod
    def _to_uint8(img: np.ndarray) -> np.ndarray:
        mn = np.nanmin(img)
        mx = np.nanmax(img)
        if mx - mn < 1e-6:
            return np.zeros_like(img, dtype=np.uint8)
        scaled = (img - mn) / (mx - mn)
        return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)

    def _tile_glcm_features(self, gray_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = gray_u8.shape
        t = self.config.glcm_tile_size
        levels = self.config.glcm_levels

        contrast_map = np.zeros((h, w), dtype=np.float32)
        homogeneity_map = np.zeros((h, w), dtype=np.float32)

        quant = (gray_u8.astype(np.float32) / 256.0 * levels).astype(np.int32)
        quant = np.clip(quant, 0, levels - 1).astype(np.uint8)

        for r0 in range(0, h, t):
            r1 = min(r0 + t, h)
            for c0 in range(0, w, t):
                c1 = min(c0 + t, w)
                tile = quant[r0:r1, c0:c1]
                if tile.size < 16:
                    continue
                glcm = graycomatrix(
                    tile,
                    distances=[1],
                    angles=[0, np.pi / 4, np.pi / 2],
                    levels=levels,
                    symmetric=True,
                    normed=True,
                )
                contrast = float(np.mean(graycoprops(glcm, "contrast")))
                homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
                contrast_map[r0:r1, c0:c1] = contrast
                homogeneity_map[r0:r1, c0:c1] = homogeneity

        return contrast_map, homogeneity_map

    def run(self, context: dict) -> dict:
        t1_gray = np.mean(context["t1_norm"], axis=-1)
        t2_gray = np.mean(context["t2_norm"], axis=-1)

        t1_u8 = self._to_uint8(t1_gray)
        t2_u8 = self._to_uint8(t2_gray)

        lbp_t1 = local_binary_pattern(
            t1_u8,
            P=self.config.lbp_points,
            R=self.config.lbp_radius,
            method="uniform",
        ).astype(np.float32)
        lbp_t2 = local_binary_pattern(
            t2_u8,
            P=self.config.lbp_points,
            R=self.config.lbp_radius,
            method="uniform",
        ).astype(np.float32)

        t1_contrast, t1_homo = self._tile_glcm_features(t1_u8)
        t2_contrast, t2_homo = self._tile_glcm_features(t2_u8)

        feats = [
            lbp_t1,
            lbp_t2,
            np.abs(lbp_t2 - lbp_t1),
            t1_contrast,
            t2_contrast,
            np.abs(t2_contrast - t1_contrast),
            t1_homo,
            t2_homo,
            np.abs(t2_homo - t1_homo),
        ]
        names = [
            "lbp_t1",
            "lbp_t2",
            "lbp_abs_delta",
            "glcm_contrast_t1",
            "glcm_contrast_t2",
            "glcm_contrast_abs_delta",
            "glcm_homogeneity_t1",
            "glcm_homogeneity_t2",
            "glcm_homogeneity_abs_delta",
        ]

        context["texture_features"] = np.stack(feats, axis=-1).astype(np.float32)
        context["texture_feature_names"] = names
        save_stage_arrays_as_tiffs(context, 6, "texture_features", ("texture_features",))
        return context
