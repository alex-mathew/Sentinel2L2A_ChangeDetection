from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.config import PipelineConfig
from src.stage01_preprocess import Preprocess
from src.stage02_intra_image_normalization import IntraImageNormalization
from src.stage03_inter_image_normalization import InterImageNormalization
from src.stage04_pixel_features import PixelFeatures
from src.stage05_neighborhood_features import NeighborhoodFeatures
from src.stage06_texture_features import TextureFeatures
from src.stage07_feature_aggregation import FeatureAggregation
from src.stage08_decision import Decision
from src.stage09_postprocess import Postprocess
from src.stage10_vectorization import Vectorization
from src.stage11_visualization import Visualization


Context = dict


@dataclass
class _StageSpec:
    name: str
    runner: Any
    input_keys: tuple[str, ...]


class ChangeDetectionPipeline:
    """Stateful pipeline that can run one stage at a time via run_next()."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.context: Context = {
            "t1_folder": config.t1_folder,
            "t2_folder": config.t2_folder,
            "output_dir": config.output_dir,
            "config": config,
        }
        self.stages = self._build_stages()
        self.current_stage_index = 0

    def _build_stages(self) -> list[_StageSpec]:
        return [
            _StageSpec("preprocess", Preprocess(self.config.stack), ("t1_folder", "t2_folder")),
            _StageSpec("intra_image_normalization", IntraImageNormalization(self.config.intra_norm), ("t1_rgb", "t2_rgb")),
            _StageSpec("inter_image_normalization", InterImageNormalization(self.config.inter_norm), ("t1_intra_norm", "t2_intra_norm")),
            _StageSpec("pixel_features", PixelFeatures(), ("t1_norm", "t2_norm")),
            _StageSpec("neighborhood_features", NeighborhoodFeatures(self.config.neighborhood), ("t1_norm", "t2_norm")),
            _StageSpec("texture_features", TextureFeatures(self.config.texture), ("t1_norm", "t2_norm")),
            _StageSpec("feature_aggregation", FeatureAggregation(), ("pixel_features", "neighborhood_features", "texture_features")),
            _StageSpec("decision", Decision(self.config.decision), ("feature_stack", "change_magnitude")),
            _StageSpec("postprocess", Postprocess(self.config.postprocess), ("raw_change_mask",)),
            _StageSpec("vectorization", Vectorization(self.config.vectorization), ("component_labels", "components", "raster_profile", "output_dir")),
            _StageSpec("visualization", Visualization(self.config.visualization), ("t1_rgb", "t2_rgb", "clean_change_mask", "output_dir")),
        ]

    def has_next(self) -> bool:
        return self.current_stage_index < len(self.stages)

    def reset(self) -> None:
        self.context = {
            "t1_folder": self.config.t1_folder,
            "t2_folder": self.config.t2_folder,
            "output_dir": self.config.output_dir,
            "config": self.config,
        }
        self.current_stage_index = 0

    def run_next(self, show_io: bool = True) -> dict:
        if not self.has_next():
            raise StopIteration("No more stages to run.")

        stage = self.stages[self.current_stage_index]
        before_keys = set(self.context.keys())

        self.context = stage.runner.run(self.context)
        after_keys = set(self.context.keys())
        output_keys = sorted(after_keys - before_keys)

        report = {
            "stage_index": self.current_stage_index + 1,
            "stage_name": stage.name,
            "input_keys": list(stage.input_keys),
            "output_keys": output_keys,
        }

        self.current_stage_index += 1

        if show_io:
            self._show_stage_io(report)

        return report

    def run_all(self, show_io: bool = False) -> dict:
        while self.has_next():
            self.run_next(show_io=show_io)
        self._write_summary()
        return self.context

    def _write_summary(self) -> None:
        summary = {
            "change_map_path": str(self.context.get("change_map_path", "")),
            "change_binary_path": str(self.context.get("change_binary_path", "")),
            "sqlite_output_path": str(self.context.get("sqlite_output_path", "")),
            "visualization_path": str(self.context.get("visualization_path", "")),
            "num_components": len(self.context.get("components", [])),
            "num_vectors": len(self.context.get("vector_features", [])),
            "decision_mode": self.config.decision.mode,
        }
        (self.config.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def _show_stage_io(self, report: dict) -> None:
        print(f"\n=== Stage {report['stage_index']}: {report['stage_name']} ===")
        print("Inputs:")
        for key in report["input_keys"]:
            if key in self.context:
                print(f"- {key}: {self._summarize(self.context[key])}")

        print("Outputs:")
        for key in report["output_keys"]:
            value = self.context.get(key)
            print(f"- {key}: {self._summarize(value)}")
            self._maybe_show_image(key, value, report["stage_name"])

    @staticmethod
    def _format_scene_timestamp(scene_name: str) -> str:
        match = re.search(r"(\d{8})", scene_name)
        if match:
            ts = match.group(1)
            return f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
        return scene_name

    def _scene_labels(self) -> tuple[str, str]:
        t1_folder = Path(self.context.get("t1_folder", ""))
        t2_folder = Path(self.context.get("t2_folder", ""))
        t1_scene = self._format_scene_timestamp(t1_folder.name) if t1_folder.name else "t1"
        t2_scene = self._format_scene_timestamp(t2_folder.name) if t2_folder.name else "t2"
        return t1_scene, t2_scene

    def _make_plot_title(self, key: str, stage_name: str) -> str:
        t1_scene, t2_scene = self._scene_labels()
        stage_label = stage_name.replace("_", " ").title()
        product_label = key.replace("_", " ").title()

        if key.startswith("t1_"):
            return f"{t1_scene} | {stage_label} | {product_label}"
        if key.startswith("t2_"):
            return f"{t2_scene} | {stage_label} | {product_label}"

        pair_label = f"{t1_scene} vs {t2_scene}"
        return f"{pair_label} | {stage_label} | {product_label}"

    @staticmethod
    def _summarize(value: Any) -> str:
        if isinstance(value, np.ndarray):
            return f"ndarray shape={value.shape}, dtype={value.dtype}"
        if isinstance(value, Path):
            return f"Path({value})"
        if isinstance(value, dict):
            return f"dict keys={list(value.keys())[:8]}"
        if isinstance(value, list):
            return f"list len={len(value)}"
        return type(value).__name__

    def _maybe_show_image(self, key: str, value: Any, stage_name: str) -> None:
        title = self._make_plot_title(key, stage_name)
        if isinstance(value, np.ndarray):
            self._show_ndarray_image(key, value, title)
            return

        if isinstance(value, Path) and value.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"} and value.exists():
            img = plt.imread(value)
            plt.figure(figsize=(8, 6))
            plt.imshow(img)
            plt.title(title, fontsize=10)
            plt.axis("off")
            plt.show()

    @staticmethod
    def _show_ndarray_image(key: str, arr: np.ndarray, title: str) -> None:
        if arr.ndim == 2:
            plt.figure(figsize=(6, 6))
            cmap = "gray" if "mask" in key or "label" in key else "viridis"
            plt.imshow(arr, cmap=cmap)
            plt.title(title, fontsize=10)
            plt.axis("off")
            plt.show()
            return

        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            img = arr.astype(np.float32)
            if img.shape[-1] == 3:
                for c in range(3):
                    p2 = np.percentile(img[..., c], 2)
                    p98 = np.percentile(img[..., c], 98)
                    denom = max(float(p98 - p2), 1e-6)
                    img[..., c] = np.clip((img[..., c] - p2) / denom, 0.0, 1.0)
            plt.figure(figsize=(7, 6))
            plt.imshow(img)
            plt.title(title, fontsize=10)
            plt.axis("off")
            plt.show()
            return

        if arr.ndim == 3 and arr.shape[-1] > 4:
            plt.figure(figsize=(6, 6))
            plt.imshow(arr[..., 0], cmap="viridis")
            plt.title(f"{title} (Band 1)", fontsize=10)
            plt.axis("off")
            plt.show()


def run_pipeline(config: PipelineConfig, show_io: bool = False) -> dict:
    pipeline = ChangeDetectionPipeline(config)
    return pipeline.run_all(show_io=show_io)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sentinel-2 RGB change detection pipeline")
    parser.add_argument("--t1-folder", required=True, help="Folder with t1 RGB band rasters")
    parser.add_argument("--t2-folder", required=True, help="Folder with t2 RGB band rasters")
    parser.add_argument("--output-dir", required=True, help="Output folder")
    parser.add_argument(
        "--mode",
        choices=["example_change_detection", "isolation_forest"],
        default="isolation_forest",
        help="Decision strategy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig.from_strings(
        t1_folder=args.t1_folder,
        t2_folder=args.t2_folder,
        output_dir=args.output_dir,
        mode=args.mode,
    )

    result = run_pipeline(config, show_io=False)

    print("Pipeline completed.")
    print(f"Output directory: {config.output_dir}")
    print(f"Detected components: {len(result.get('components', []))}")
    print(f"SQLite output: {result.get('sqlite_output_path')}")
    print(f"Visualization: {result.get('visualization_path')}")


if __name__ == "__main__":
    main()
