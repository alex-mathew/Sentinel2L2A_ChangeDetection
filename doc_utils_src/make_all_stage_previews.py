from pathlib import Path
import numpy as np
import rasterio
from PIL import Image

root = Path(__file__).resolve().parent.parent
stage_root = root / 'outputs' / 'stage_tiffs'
prev_root = root / 'outputs' / 'previews' / 'stages'
prev_root.mkdir(parents=True, exist_ok=True)


def to_u8(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == np.bool_:
        return (a.astype(np.uint8) * 255)
    lo = float(np.percentile(a, 2))
    hi = float(np.percentile(a, 98))
    if hi <= lo:
        lo = float(np.min(a))
        hi = float(np.max(a))
    if hi <= lo:
        return np.zeros_like(a, dtype=np.uint8)
    return (np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)


def save_preview(tif_path: Path, out_path: Path) -> None:
    with rasterio.open(tif_path) as ds:
        count = ds.count
        name = tif_path.stem.lower()
        if name == 'component_labels':
            lbl = ds.read(1).astype(np.int64)
            rgb = np.zeros((lbl.shape[0], lbl.shape[1], 3), dtype=np.uint8)
            rgb[..., 0] = (lbl * 37) % 255
            rgb[..., 1] = (lbl * 73) % 255
            rgb[..., 2] = (lbl * 19) % 255
            rgb[lbl == 0] = 0
            img = Image.fromarray(rgb, mode='RGB')
        elif count >= 3 and ('rgb' in name or 'norm' in name):
            r = to_u8(ds.read(1)); g = to_u8(ds.read(2)); b = to_u8(ds.read(3))
            img = Image.fromarray(np.stack([r, g, b], axis=-1), mode='RGB')
        else:
            band = to_u8(ds.read(1))
            img = Image.fromarray(band, mode='L')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))

for tif in sorted(stage_root.rglob('*.tif')):
    stage = tif.parent.name
    out = prev_root / stage / f"{tif.stem}.png"
    try:
        save_preview(tif, out)
        print('saved', out)
    except Exception as e:
        print('failed', tif, e)
