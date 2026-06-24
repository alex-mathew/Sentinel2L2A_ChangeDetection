"""Sentinel-2 RGB change detection package."""

from .config import PipelineConfig
from .stage01_preprocess import Preprocess
from .stage02_intra_image_normalization import IntraImageNormalization
from .stage03_inter_image_normalization import InterImageNormalization
from .stage04_pixel_features import PixelFeatures
from .stage05_neighborhood_features import NeighborhoodFeatures
from .stage06_texture_features import TextureFeatures
from .stage07_feature_aggregation import FeatureAggregation
from .stage08_decision import Decision
from .stage09_postprocess import Postprocess
from .stage10_vectorization import Vectorization

try:
    from .stage11_visualization import Visualization
except Exception:  # pragma: no cover - optional import guard for non-plotting workflows
    Visualization = None

__all__ = [
    "PipelineConfig",
    "Preprocess",
    "IntraImageNormalization",
    "InterImageNormalization",
    "PixelFeatures",
    "NeighborhoodFeatures",
    "TextureFeatures",
    "FeatureAggregation",
    "Decision",
    "Postprocess",
    "Vectorization",
    "Visualization",
]
