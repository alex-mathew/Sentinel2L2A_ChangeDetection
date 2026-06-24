from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from src.config import VisualizationConfig


@dataclass
class Visualization:
    config: VisualizationConfig

    @staticmethod
    def _format_scene_timestamp(scene_name: str) -> str:
        match = re.search(r"(\d{8})", scene_name)
        if match:
            ts = match.group(1)
            return f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
        return scene_name

    @staticmethod
    def _display_rgb(rgb: np.ndarray) -> np.ndarray:
        out = np.empty_like(rgb, dtype=np.float32)
        for i in range(rgb.shape[-1]):
            b = rgb[..., i]
            p2 = np.percentile(b, 2)
            p98 = np.percentile(b, 98)
            denom = max(p98 - p2, 1e-6)
            out[..., i] = np.clip((b - p2) / denom, 0.0, 1.0)
        return out

    def run(self, context: dict) -> dict:
        out_dir: Path = context["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)

        t1_scene = self._format_scene_timestamp(Path(context["t1_folder"]).name)
        t2_scene = self._format_scene_timestamp(Path(context["t2_folder"]).name)

        t1 = self._display_rgb(context["t1_rgb"])
        t2 = self._display_rgb(context["t2_rgb"])
        mask = context["clean_change_mask"]

        fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

        axes[0].imshow(t1)
        axes[0].set_title(f"{t1_scene} | Stage 11 | Original RGB")
        axes[0].axis("off")

        axes[1].imshow(t2)
        axes[1].set_title(f"{t2_scene} | Stage 11 | Original RGB")
        axes[1].axis("off")

        axes[2].imshow(t2)
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[..., 0] = 1.0
        overlay[..., 3] = mask * self.config.overlay_alpha
        axes[2].imshow(overlay)
        axes[2].set_title(f"{t1_scene} vs {t2_scene} | Stage 11 | Detected Change Overlay")
        axes[2].axis("off")

        fig_path = out_dir / self.config.output_figure_name
        fig.savefig(fig_path, dpi=200)
        plt.close(fig)

        context["visualization_path"] = fig_path
        return context
