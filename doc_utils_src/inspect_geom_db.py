import sqlite3
import rasterio
from pathlib import Path

root = Path(__file__).resolve().parent.parent
db = root / 'outputs' / 'change_features.sqlite'
lab = root / 'outputs' / 'stage_tiffs' / 'stage_09_postprocess' / 'component_labels.tif'

con = sqlite3.connect(db)
cur = con.cursor()
print('schema:')
for r in cur.execute("PRAGMA table_info(change_features)"):
    print(r)
row = cur.execute('SELECT id, geometry_wkt FROM change_features LIMIT 1').fetchone()
print('sample_id', row[0])
print('sample_wkt_prefix', row[1][:220])
con.close()

with rasterio.open(lab) as ds:
    print('raster_crs', ds.crs)
    print('raster_epsg', ds.crs.to_epsg() if ds.crs else None)
