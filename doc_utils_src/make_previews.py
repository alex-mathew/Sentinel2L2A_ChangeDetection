from pathlib import Path
import numpy as np
import rasterio
from PIL import Image

root = Path(__file__).resolve().parent.parent
out_dir = root / 'outputs'
prev_dir = out_dir / 'previews'
prev_dir.mkdir(parents=True, exist_ok=True)

inputs = {
    'change_map': out_dir / 'change_map.tif',
    'change_binary': out_dir / 'change_binary.tif',
    'raw_change_mask': out_dir / 'stage_tiffs' / 'stage_08_decision' / 'raw_change_mask.tif',
    'clean_change_mask': out_dir / 'stage_tiffs' / 'stage_09_postprocess' / 'clean_change_mask.tif',
    'component_labels': out_dir / 'stage_tiffs' / 'stage_09_postprocess' / 'component_labels.tif',
}

def to_uint8(a):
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

for name, path in inputs.items():
    if not path.exists():
        print('missing', path)
        continue
    with rasterio.open(path) as src:
        arr = src.read()
    if arr.shape[0] >= 3 and name not in {'component_labels'}:
        rgb = np.stack([to_uint8(arr[0]), to_uint8(arr[1]), to_uint8(arr[2])], axis=-1)
        img = Image.fromarray(rgb, mode='RGB')
    else:
        band = arr[0]
        if name == 'component_labels':
            # pseudo-color labels for visual separation
            lbl = band.astype(np.int64)
            rgb = np.zeros((lbl.shape[0], lbl.shape[1], 3), dtype=np.uint8)
            rgb[..., 0] = (lbl * 37) % 255
            rgb[..., 1] = (lbl * 73) % 255
            rgb[..., 2] = (lbl * 19) % 255
            rgb[lbl == 0] = 0
            img = Image.fromarray(rgb, mode='RGB')
        else:
            g = to_uint8(band)
            img = Image.fromarray(g, mode='L')
    out = prev_dir / f'{name}.png'
    img.save(out)
    print('saved', out)
