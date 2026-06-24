import json
from pathlib import Path
from time import perf_counter

import numpy as np
from src.config import PipelineConfig
from src.pipeline import run_pipeline

root = Path(__file__).resolve().parent.parent
data_dir = root / 'data'
folders = sorted([p for p in data_dir.iterdir() if p.is_dir()])
if len(folders) < 2:
    raise SystemExit('Need at least two date folders in data/')

t1, t2 = folders[0], folders[1]
modes = ['example_change_detection', 'isolation_forest']
rows = []
bench_dir = root / 'outputs' / 'method_benchmark'
bench_dir.mkdir(parents=True, exist_ok=True)

for mode in modes:
    out = bench_dir / mode
    cfg = PipelineConfig.from_strings(str(t1), str(t2), str(out), mode=mode)
    cfg.decision.spatial_refine = True

    t0 = perf_counter()
    ctx = run_pipeline(cfg, show_io=False)
    dt = perf_counter() - t0

    mask = ctx['clean_change_mask'].astype(bool)
    cm = ctx['change_magnitude'].astype('float32')

    change_pct = float(mask.mean() * 100.0)
    comps = ctx.get('components', [])
    comp_sizes = np.array([c['pixel_count'] for c in comps], dtype=float)
    median_comp = float(np.median(comp_sizes)) if comp_sizes.size else 0.0
    p90_comp = float(np.percentile(comp_sizes, 90)) if comp_sizes.size else 0.0
    n_comp = int(len(comps))

    if np.any(mask) and np.any(~mask):
        sep = float(np.median(cm[mask]) / (np.median(cm[~mask]) + 1e-6))
    else:
        sep = 0.0

    frag = float(n_comp / (change_pct + 1e-6))
    quality = float(sep * np.log1p(max(median_comp, 0.0)) / (1.0 + frag)) if median_comp > 0 else 0.0

    rows.append({
        'mode': mode,
        'runtime_s': dt,
        'change_pct': change_pct,
        'components': n_comp,
        'median_component_px': median_comp,
        'p90_component_px': p90_comp,
        'separation_ratio': sep,
        'fragmentation': frag,
        'quality_score': quality,
    })

rows = sorted(rows, key=lambda r: r['quality_score'], reverse=True)
header = ['mode', 'runtime_s', 'change_pct', 'components', 'median_component_px', 'p90_component_px', 'separation_ratio', 'fragmentation', 'quality_score']
print(' | '.join(header))
for r in rows:
    print(' | '.join([
        r['mode'],
        f"{r['runtime_s']:.2f}",
        f"{r['change_pct']:.3f}",
        str(r['components']),
        f"{r['median_component_px']:.1f}",
        f"{r['p90_component_px']:.1f}",
        f"{r['separation_ratio']:.3f}",
        f"{r['fragmentation']:.3f}",
        f"{r['quality_score']:.3f}",
    ]))

out_json = bench_dir / 'benchmark_summary.json'
out_json.write_text(json.dumps(rows, indent=2), encoding='utf-8')
print('\nSaved', out_json)
