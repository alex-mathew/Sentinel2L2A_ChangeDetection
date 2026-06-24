from pathlib import Path
import numpy as np
import rasterio
from PIL import Image

root = Path(__file__).resolve().parent.parent
out_dir = root / 'outputs'
stage_root = out_dir / 'stage_tiffs'
prev_root = out_dir / 'previews' / 'stages'
prev_root.mkdir(parents=True, exist_ok=True)


def to_u8(a: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == np.bool_:
        return (a.astype(np.uint8) * 255)
    if np.issubdtype(a.dtype, np.integer) and a.min() >= 0 and a.max() <= 1:
        return (a.astype(np.uint8) * 255)
    lo = float(np.percentile(a, p_low))
    hi = float(np.percentile(a, p_high))
    if hi <= lo:
        lo = float(np.min(a))
        hi = float(np.max(a))
    if hi <= lo:
        return np.zeros_like(a, dtype=np.uint8)
    b = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return (b * 255).astype(np.uint8)


def save_preview(tif_path: Path, out_path: Path) -> None:
    with rasterio.open(tif_path) as src:
        arr = src.read()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if arr.shape[0] >= 3 and 'component_labels' not in tif_path.name:
        rgb = np.stack([to_u8(arr[0]), to_u8(arr[1]), to_u8(arr[2])], axis=-1)
        Image.fromarray(rgb, mode='RGB').save(out_path)
        return

    band = arr[0]
    if 'component_labels' in tif_path.name:
        lbl = band.astype(np.int64)
        rgb = np.zeros((lbl.shape[0], lbl.shape[1], 3), dtype=np.uint8)
        rgb[..., 0] = (lbl * 37) % 255
        rgb[..., 1] = (lbl * 73) % 255
        rgb[..., 2] = (lbl * 19) % 255
        rgb[lbl == 0] = 0
        Image.fromarray(rgb, mode='RGB').save(out_path)
    else:
        Image.fromarray(to_u8(band), mode='L').save(out_path)


selected = {
    'stage_01_preprocess': ['t1_rgb.tif', 't2_rgb.tif'],
    'stage_02_intra_image_normalization': ['t1_intra_norm.tif', 't2_intra_norm.tif'],
    'stage_03_inter_image_normalization': ['t1_norm.tif', 't2_norm.tif'],
    'stage_04_pixel_features': ['change_magnitude.tif', 'pixel_features.tif'],
    'stage_05_neighborhood_features': ['neighborhood_features.tif'],
    'stage_06_texture_features': ['texture_features.tif'],
    'stage_07_feature_aggregation': ['feature_stack.tif'],
    'stage_08_decision': ['raw_change_mask.tif'],
    'stage_09_postprocess': ['clean_change_mask.tif', 'component_labels.tif'],
}

for stage, files in selected.items():
    for f in files:
        tif = stage_root / stage / f
        if not tif.exists():
            print('missing', tif)
            continue
        png = prev_root / stage / f.replace('.tif', '.png')
        save_preview(tif, png)
        print('saved', png)

# Stage 11 already has png output, create a convenience copy for section consistency
overview = out_dir / 'change_detection_overview.png'
if overview.exists():
    dst = prev_root / 'stage_11_visualization' / 'change_detection_overview.png'
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(overview.read_bytes())
    print('saved', dst)
