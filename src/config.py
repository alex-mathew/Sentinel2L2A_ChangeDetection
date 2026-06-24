from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


DecisionMode = Literal[
    "example_change_detection",
    "isolation_forest",
]
IntraNormMethod = Literal["simple_percentile", "homomorphic_mad"]
InterNormMethod = Literal["shared_robust_zscore", "reference_mad_match"]


@dataclass
class StackConfig:
    """Input discovery and validation settings."""

    red_keywords: tuple[str, ...] = ("b04", "red", "r")
    green_keywords: tuple[str, ...] = ("b03", "green", "g")
    blue_keywords: tuple[str, ...] = ("b02", "blue", "b")


@dataclass
class IntraImageNormConfig:
    """Per-image normalization settings."""

    method: IntraNormMethod = "homomorphic_mad"
    lower_percentile: float = 1.0
    upper_percentile: float = 99.0
    eps: float = 1e-6
    homomorphic_sigma: float = 200.0
    mad_eps: float = 1e-6
    mad_clip: float = 6.0


@dataclass
class InterImageNormConfig:
    """Cross-date robust normalization settings."""

    method: InterNormMethod = "reference_mad_match"
    reference_date: Literal["t1", "t2"] = "t1"
    eps: float = 1e-6


@dataclass
class NeighborhoodConfig:
    """Neighborhood feature extraction settings."""

    variance_windows: tuple[int, ...] = (3, 7, 15)
    gaussian_sigmas: tuple[float, ...] = (1.0, 2.5, 5.0)


@dataclass
class TextureConfig:
    """Texture feature extraction settings."""

    lbp_radius: int = 2
    lbp_points: int = 16
    glcm_tile_size: int = 64
    glcm_levels: int = 32


@dataclass
class DecisionConfig:
    """Decision settings."""

    mode: DecisionMode = "isolation_forest"
    threshold_quantile: float = 0.90
    isolation_forest_contamination: float = 0.10
    isolation_forest_random_state: int = 42
    use_pct_before_isolation_forest: bool = False
    pct_variance_retained: float = 0.999
    spatial_refine: bool = False
    spatial_refine_weight: float = 0.60
    spatial_refine_sigma: float = 1.2
    spatial_refine_iterations: int = 3


@dataclass
class PostprocessConfig:
    """Morphological denoising and component filtering settings."""

    min_object_pixels: int = 40
    opening_radius: int = 1
    closing_radius: int = 3
    border_hard_clip_pixels: int = 8
    remove_border_components: bool = False
    border_buffer_pixels: int = 0
    border_remove_linear_only: bool = True
    border_linear_min_aspect_ratio: float = 6.0
    border_linear_max_fill_ratio: float = 0.25
    border_linear_min_span_pixels: int = 40
    border_linear_max_thickness_pixels: int = 5
    border_linear_min_contact_pixels: int = 48
    output_change_map_name: str = "change_map.tif"
    output_change_binary_name: str = "change_binary.tif"


@dataclass
class VectorizationConfig:
    """Vectorization and storage settings."""

    min_component_pixels: int = 50
    output_sqlite_name: str = "change_features.sqlite"
    enable_spatialite: bool = True
    spatialite_extension_path: str | None = None


@dataclass
class VisualizationConfig:
    """Visualization settings."""

    overlay_alpha: float = 0.4
    output_figure_name: str = "change_detection_overview.png"


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    t1_folder: Path
    t2_folder: Path
    output_dir: Path
    stack: StackConfig = field(default_factory=StackConfig)
    intra_norm: IntraImageNormConfig = field(default_factory=IntraImageNormConfig)
    inter_norm: InterImageNormConfig = field(default_factory=InterImageNormConfig)
    neighborhood: NeighborhoodConfig = field(default_factory=NeighborhoodConfig)
    texture: TextureConfig = field(default_factory=TextureConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    vectorization: VectorizationConfig = field(default_factory=VectorizationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    @staticmethod
    def from_strings(t1_folder: str, t2_folder: str, output_dir: str, mode: DecisionMode = "isolation_forest") -> "PipelineConfig":
        cfg = PipelineConfig(
            t1_folder=Path(t1_folder),
            t2_folder=Path(t2_folder),
            output_dir=Path(output_dir),
        )
        cfg.decision.mode = mode
        return cfg
