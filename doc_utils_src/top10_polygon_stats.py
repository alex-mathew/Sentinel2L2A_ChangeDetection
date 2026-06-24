import sqlite3
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import geometry_mask

root = Path(__file__).resolve().parent.parent
db = root / 'outputs' / 'change_features.sqlite'
t1_path = root / 'outputs' / 'stage_tiffs' / 'stage_01_preprocess' / 't1_rgb.tif'
t2_path = root / 'outputs' / 'stage_tiffs' / 'stage_01_preprocess' / 't2_rgb.tif'
cm_path = root / 'outputs' / 'stage_tiffs' / 'stage_04_pixel_features' / 'change_magnitude.tif'
ids = [70, 74, 83, 84, 94, 131, 142, 143, 146, 148]


def parse_ring(txt):
    pts = []
    for pair in txt.split(','):
        p = pair.strip().split()
        if len(p) >= 2:
            pts.append([float(p[0]), float(p[1])])
    return pts


def parse_polygon_body(body):
    rings = []
    depth = 0
    cur = []
    for ch in body:
        if ch == '(':
            depth += 1
            if depth == 1:
                cur = []
                continue
        if ch == ')':
            depth -= 1
            if depth == 0:
                rings.append(parse_ring(''.join(cur)))
                cur = []
                continue
        if depth >= 1:
            cur.append(ch)
    return rings


def wkt_to_geom(s):
    s = s.strip()
    if s.startswith('POLYGON'):
        body = s[len('POLYGON'):].strip()
        if body.startswith('(') and body.endswith(')'):
            body = body[1:-1]
        rings = parse_polygon_body(body)
        return {'type': 'Polygon', 'coordinates': rings}
    if s.startswith('MULTIPOLYGON'):
        body = s[len('MULTIPOLYGON'):].strip()
        if body.startswith('(') and body.endswith(')'):
            body = body[1:-1]
        polys = []
        depth = 0
        cur = []
        for ch in body:
            if ch == '(':
                depth += 1
                if depth == 1:
                    cur = []
                    continue
            if ch == ')':
                depth -= 1
                if depth == 0:
                    poly_body = ''.join(cur)
                    polys.append(parse_polygon_body(poly_body))
                    cur = []
                    continue
            if depth >= 1:
                cur.append(ch)
        return {'type': 'MultiPolygon', 'coordinates': polys}
    return {'type': 'GeometryCollection', 'geometries': []}


con = sqlite3.connect(db)
cur = con.cursor()
q = 'SELECT id, area_m2, geometry_wkt FROM change_features WHERE id IN ({}) ORDER BY area_m2 DESC'.format(','.join(str(i) for i in ids))
rows = cur.execute(q).fetchall()
con.close()

with rasterio.open(t1_path) as ds1, rasterio.open(t2_path) as ds2, rasterio.open(cm_path) as dscm:
    t1 = ds1.read().astype(np.float32)
    t2 = ds2.read().astype(np.float32)
    cm = dscm.read(1).astype(np.float32)
    transform = ds1.transform
    out_shape = (ds1.height, ds1.width)

    for pid, area_m2, geom_wkt in rows:
        geom = wkt_to_geom(geom_wkt)
        mask = geometry_mask([geom], out_shape=out_shape, transform=transform, invert=True)
        n = int(mask.sum())
        if n == 0:
            print(f'{pid}|EMPTY')
            continue
        t1m = t1[:, mask]
        t2m = t2[:, mask]
        d = t2m - t1m
        absd = np.abs(d)
        i1 = np.mean(t1m, axis=0)
        i2 = np.mean(t2m, axis=0)
        di = i2 - i1
        cmv = cm[mask]
        print(f"{pid}|area={area_m2:.1f}|pix={n}|di={float(np.mean(di)):.4f}|absd={float(np.mean(absd)):.4f}|cm={float(np.mean(cmv)):.4f}|dr={float(np.mean(d[0])):.4f}|dg={float(np.mean(d[1])):.4f}|db={float(np.mean(d[2])):.4f}")
