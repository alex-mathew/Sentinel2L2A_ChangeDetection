from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio.features import shapes
from rasterio.warp import transform_geom

from src.config import VectorizationConfig
from src.utils import estimate_pixel_area_m2


@dataclass
class Vectorization:
    config: VectorizationConfig

    @staticmethod
    def _try_load_spatialite_extension(conn: sqlite3.Connection, extension_path: str | None) -> bool:
        candidates = [extension_path] if extension_path else ["mod_spatialite", "libspatialite"]
        conn.enable_load_extension(True)
        try:
            for candidate in candidates:
                if not candidate:
                    continue
                try:
                    conn.load_extension(candidate)
                    return True
                except sqlite3.OperationalError:
                    continue
            return False
        finally:
            conn.enable_load_extension(False)

    def _create_standard_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE change_features (
                id INTEGER PRIMARY KEY,
                date_before TEXT NOT NULL,
                date_after TEXT NOT NULL,
                area_m2 REAL NOT NULL,
                confidence REAL NOT NULL,
                source_epsg INTEGER,
                geometry_geojson_4326 TEXT NOT NULL
            )
            """
        )

    def _create_spatialite_table(self, conn: sqlite3.Connection, epsg: int) -> None:
        conn.execute("SELECT InitSpatialMetaData(1)")
        conn.execute(
            """
            CREATE TABLE change_features (
                id INTEGER PRIMARY KEY,
                date_before TEXT NOT NULL,
                date_after TEXT NOT NULL,
                area_m2 REAL NOT NULL,
                confidence REAL NOT NULL,
                source_epsg INTEGER,
                geometry_geojson_4326 TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "SELECT AddGeometryColumn('change_features', 'geometry', ?, 'MULTIPOLYGON', 'XY')",
            (int(epsg),),
        )

    @staticmethod
    def _as_multipolygon_coords(geom: dict) -> list:
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            return [coords]
        if gtype == "MultiPolygon":
            return coords
        return []

    @classmethod
    def _merge_geometries(cls, g1: dict, g2: dict) -> dict:
        c1 = cls._as_multipolygon_coords(g1)
        c2 = cls._as_multipolygon_coords(g2)
        merged = c1 + c2
        if not merged:
            return {"type": "GeometryCollection", "geometries": []}
        if len(merged) == 1:
            return {"type": "Polygon", "coordinates": merged[0]}
        return {"type": "MultiPolygon", "coordinates": merged}

    @staticmethod
    def _extract_scene_date(folder_path: Path) -> str:
        token = folder_path.name[-8:]
        try:
            return datetime.strptime(token, "%Y%m%d").date().isoformat()
        except ValueError:
            return folder_path.name

    @staticmethod
    def _ring_to_wkt(ring: list[list[float]]) -> str:
        pts = ", ".join(f"{float(x)} {float(y)}" for x, y in ring)
        return f"({pts})"

    @classmethod
    def _geometry_to_wkt(cls, geom: dict) -> str:
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            rings = ", ".join(cls._ring_to_wkt(ring) for ring in coords)
            return f"POLYGON ({rings})"
        if gtype == "MultiPolygon":
            polys = []
            for poly in coords:
                rings = ", ".join(cls._ring_to_wkt(ring) for ring in poly)
                polys.append(f"({rings})")
            return f"MULTIPOLYGON ({', '.join(polys)})"
        return "GEOMETRYCOLLECTION EMPTY"

    @staticmethod
    def _geometry_to_geojson_4326_text(geom: dict, source_crs: str | None) -> str:
        if source_crs:
            try:
                geom_4326 = transform_geom(source_crs, "EPSG:4326", geom, precision=9)
                return json.dumps(geom_4326, separators=(",", ":"))
            except Exception:
                pass
        return json.dumps(geom, separators=(",", ":"))

    def _write_sqlite(
        self,
        db_path: Path,
        features: list[dict],
        date_before: str,
        date_after: str,
        epsg: int | None,
        source_crs: str | None,
    ) -> bool:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        recreate_file = True
        if db_path.exists():
            try:
                db_path.unlink()
            except PermissionError:
                # File may be open in another process (e.g., viewer/notebook handle).
                # Fall back to resetting table contents in-place.
                recreate_file = False

        with sqlite3.connect(db_path, timeout=10.0) as conn:
            if not recreate_file:
                conn.execute("DROP TABLE IF EXISTS change_features")

            use_spatialite = False
            if self.config.enable_spatialite and epsg is not None:
                loaded = self._try_load_spatialite_extension(conn, self.config.spatialite_extension_path)
                if loaded:
                    try:
                        self._create_spatialite_table(conn, epsg)
                        use_spatialite = True
                    except sqlite3.DatabaseError:
                        conn.execute("DROP TABLE IF EXISTS change_features")
                        self._create_standard_table(conn)
                else:
                    self._create_standard_table(conn)
            else:
                self._create_standard_table(conn)

            max_area = max((float(f["properties"]["area_m2"]) for f in features), default=1.0)
            rows = []
            spatial_rows = []
            for feat in features:
                label_id = int(feat["properties"]["label"])
                area = float(feat["properties"]["area_m2"])
                conf = min(1.0, max(0.0, area / max_area)) if max_area > 0 else 0.0
                wkt = self._geometry_to_wkt(feat["geometry"])
                geojson_4326 = self._geometry_to_geojson_4326_text(feat["geometry"], source_crs)
                rows.append(
                    (
                        label_id,
                        date_before,
                        date_after,
                        area,
                        conf,
                        epsg,
                        geojson_4326,
                    )
                )
                if use_spatialite and epsg is not None:
                    spatial_rows.append(
                        (label_id, date_before, date_after, area, conf, epsg, geojson_4326, wkt, int(epsg))
                    )

            if use_spatialite and epsg is not None:
                conn.executemany(
                    """
                    INSERT INTO change_features (
                        id,
                        date_before,
                        date_after,
                        area_m2,
                        confidence,
                        source_epsg,
                        geometry_geojson_4326,
                        geometry
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, GeomFromText(?, ?))
                    """,
                    spatial_rows,
                )
            else:
                conn.executemany(
                    """
                    INSERT INTO change_features (
                        id,
                        date_before,
                        date_after,
                        area_m2,
                        confidence,
                        source_epsg,
                        geometry_geojson_4326
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
            return use_spatialite

    def run(self, context: dict) -> dict:
        output_dir: Path = context["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)

        t1_folder = Path(context["t1_folder"])
        t2_folder = Path(context["t2_folder"])
        date_before = self._extract_scene_date(t1_folder)
        date_after = self._extract_scene_date(t2_folder)

        labels = context["component_labels"]
        profile = context["raster_profile"]
        transform = profile["transform"]
        crs = profile.get("crs")
        epsg = crs.to_epsg() if crs is not None else None
        source_crs = crs.to_string() if crs is not None else None
        pixel_area = estimate_pixel_area_m2(transform)

        component_by_label = {c["label"]: c for c in context["components"]}

        features_by_label: dict[int, dict] = {}
        for geom, value in shapes(labels.astype(np.int32), mask=labels > 0, transform=transform):
            label_id = int(value)
            comp = component_by_label.get(label_id)
            if comp is None:
                continue
            if comp["pixel_count"] < self.config.min_component_pixels:
                continue

            area_m2 = comp["pixel_count"] * pixel_area
            if label_id not in features_by_label:
                features_by_label[label_id] = {
                    "type": "Feature",
                    "geometry": geom,
                    "properties": {
                        "label": label_id,
                        "pixel_count": int(comp["pixel_count"]),
                        "area_m2": float(area_m2),
                    },
                }
            else:
                # Some rasters can emit multiple geometry parts for one label.
                features_by_label[label_id]["geometry"] = self._merge_geometries(
                    features_by_label[label_id]["geometry"],
                    geom,
                )

        features = list(features_by_label.values())

        sqlite_path = output_dir / self.config.output_sqlite_name
        used_spatialite = self._write_sqlite(sqlite_path, features, date_before, date_after, epsg, source_crs)

        context["vector_features"] = features
        context["sqlite_output_path"] = sqlite_path
        context["vector_output_path"] = sqlite_path
        context["vector_epsg"] = epsg
        context["vector_geometry_storage"] = "spatialite" if used_spatialite else "geojson_4326"
        return context
