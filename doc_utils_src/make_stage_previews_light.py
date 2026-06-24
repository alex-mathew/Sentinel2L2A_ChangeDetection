from pathlib import Path
import numpy as np
import rasterio
from PIL import Image

root = Path(__file__).resolve().parent.parent
out_dir = root / 'outputs'
stage_root = out_dir / 'stage_tiffs'
prev_root = out_dir / 'previews' / 'stages'
prev_root.mkdir(parents=True, exist_ok=True)


def to_u8(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == np.bool_:
        return (a.astype(np.uint8) * 255)
    if np.issubdtype(a.dtype, np.integer) and a.min() >= 0 and a.max() <= 1:
        return (a.astype(np.uint8) * 255)
    lo = float(np.percentile(a, 2))
    hi = float(np.percentile(a, 98))
    if hi <= lo:
        lo = float(np.min(a))
        hi = float(np.max(a))
    if hi <= lo:
        return np.zeros_like(a, dtype=np.uint8)
    b = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return (b * 255).astype(np.uint8)


def save_rgb(path: Path, out: Path):
    with rasterio.open(path) as src:
        r = to_u8(src.read(1))
        g = to_u8(src.read(2))
        b = to_u8(src.read(3))
    rgb = np.stack([r, g, b], axis=-1)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode='RGB').save(str(out))


def save_gray(path: Path, out: Path, band: int = 1):
    with rasterio.open(path) as src:
        a = src.read(band)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_u8(a), mode='L').save(str(out))


def save_labels(path: Path, out: Path):
    with rasterio.open(path) as src:
        lbl = src.read(1).astype(np.int64)
    rgb = np.zeros((lbl.shape[0], lbl.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = (lbl * 37) % 255
    rgb[..., 1] = (lbl * 73) % 255
    rgb[..., 2] = (lbl * 19) % 255
    rgb[lbl == 0] = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode='RGB').save(str(out))

items = [
    ('stage_01_preprocess', stage_root/'stage_01_preprocess'/'t1_rgb.tif', 'rgb'),
    ('stage_02_intra_image_normalization', stage_root/'stage_02_intra_image_normalization'/'t1_intra_norm.tif', 'rgb'),
    ('stage_03_inter_image_normalization', stage_root/'stage_03_inter_image_normalization'/'t1_norm.tif', 'rgb'),
    ('stage_04_pixel_features', stage_root/'stage_04_pixel_features'/'change_magnitude.tif', 'gray'),
    ('stage_05_neighborhood_features', stage_root/'stage_05_neighborhood_features'/'neighborhood_features.tif', 'gray'),
    ('stage_06_texture_features', stage_root/'stage_06_texture_features'/'texture_features.tif', 'gray'),
    ('stage_07_feature_aggregation', stage_root/'stage_07_feature_aggregation'/'feature_stack.tif', 'gray'),
    ('stage_08_decision', stage_root/'stage_08_decision'/'raw_change_mask.tif', 'gray'),
    ('stage_09_postprocess_clean', stage_root/'stage_09_postprocess'/'clean_change_mask.tif', 'gray'),
    ('stage_09_postprocess_labels', stage_root/'stage_09_postprocess'/'component_labels.tif', 'labels'),
]

for name, path, typ in items:
    if not path.exists():
        print('missing', path)
        continue
    out = prev_root / f'{name}.png'
    if typ == 'rgb':
        save_rgb(path, out)
    elif typ == 'labels':
        save_labels(path, out)
    else:
        save_gray(path, out, band=1)
    print('saved', out)

over = out_dir/'change_detection_overview.png'
if over.exists():
    dst = prev_root/'stage_11_visualization.png'
    dst.write_bytes(over.read_bytes())
    print('saved', dst)
