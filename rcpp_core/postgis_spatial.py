"""PostGIS 研究区图层及旧空间库导入。"""
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3


LAYERS = ("rps", "poi", "od_region", "od_flow", "roads")


def _road_layers(root):
    import geopandas as gpd
    import pandas as pd
    from tools.data_flow_tool.import_spatialite_tool import _concat_shapefiles, _list_roads_shps

    frames = []
    for path in _list_roads_shps(root, None):
        crs = gpd.read_file(path, rows=1).crs
        frames.append(_concat_shapefiles([path]).assign(rcpp_source_file=path.name,
                                                       rcpp_source_crs=str(crs or "EPSG:4326")))
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")


def connection_dsn():
    value = os.environ.get("RCPP_POSTGIS_DSN")
    if value is not None:
        return value.strip()
    path = os.environ.get("RCPP_POSTGIS_DSN_FILE")
    return Path(path).read_text(encoding="utf-8").strip() if path else ""


def configured():
    return bool(connection_dsn())


def _identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,63}", value):
        raise ValueError(f"无效的空间表名或研究区标识 {value!r}")
    return f'"{value}"'


def _schema(area):
    _identifier(area)
    return "rcpp_geo_" + area.lower()


def _engine():
    from sqlalchemy import create_engine

    return create_engine(connection_dsn().replace("postgresql://", "postgresql+psycopg://", 1))


def import_layers(area, layers, images):
    from sqlalchemy import text

    schema = _schema(area)
    engine = _engine()
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
            conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {_identifier(schema)}"))
            for name, frame in layers.items():
                _identifier(name)
                frame = frame.rename_geometry("geom") if frame.geometry.name != "geom" else frame
                frame = frame.assign(_source_order=range(len(frame)))
                frame.to_postgis(name, conn, schema=schema, if_exists="replace", index=False)
            images.to_sql("bsv_image", conn, schema=schema, if_exists="replace", index=False)
            conn.execute(text(f"CREATE TABLE IF NOT EXISTS {_identifier(schema)}.source_revision "
                              "(singleton boolean PRIMARY KEY CHECK (singleton), imported_at timestamptz NOT NULL)"))
            conn.execute(text(f"INSERT INTO {_identifier(schema)}.source_revision VALUES (true, now()) "
                              "ON CONFLICT (singleton) DO UPDATE SET imported_at=excluded.imported_at"))
    finally:
        engine.dispose()
    return {**{name: len(frame) for name, frame in layers.items()}, "bsv_image": len(images)}


def import_spatialite(area, path, district=None):
    import geopandas as gpd
    import pandas as pd

    path = Path(path).resolve()
    layers = {name: gpd.read_file(path, layer=name) for name in LAYERS}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        images = pd.read_sql_query("SELECT image_name,image_path FROM bsv_image", conn)
    if district is not None:
        from tools.review_tool.data_loader import ReviewDataLoader
        layers["review_poi"] = ReviewDataLoader(Path(district) / "POI").load_poi_data()
        layers["roads"] = _road_layers(Path(district))
    return import_layers(area, layers, images)


def import_district(area, district):
    from tempfile import TemporaryDirectory
    import geopandas as gpd
    import pandas as pd
    from tools.data_flow_tool.import_spatialite_tool import (
        _concat_shapefiles, _promote_to_multi, collect_bsv_image_rows, merge_poi_csvs,
    )
    from tools.review_tool.data_loader import ReviewDataLoader

    root = Path(district).resolve()
    with TemporaryDirectory() as directory:
        merged = Path(directory) / "poi.csv"
        merge_poi_csvs(root / "POI", merged)
        data = pd.read_csv(merged, encoding="utf-8")
    poi = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data.lng, data.lat), crs="EPSG:4326")
    poi["geometry"] = poi.geometry.map(_promote_to_multi)
    rps = _concat_shapefiles(sorted((root / "RPS").rglob("*.shp")))
    source_paths = sorted((root / "RPS").rglob("*.shp"))
    source_ids = []
    for path in source_paths:
        source_ids.extend(f"{path.stem}:{value}" for value in gpd.read_file(path, columns=["ID"]).ID)
    rps["rcpp_rps_id"] = source_ids
    layers = {
        "rps": rps,
        "od_region": _concat_shapefiles(sorted((root / "OD").rglob("regions.shp"))),
        "od_flow": _concat_shapefiles(sorted((root / "OD").rglob("od_flows.shp"))),
        "roads": _road_layers(root),
        "poi": poi, "review_poi": ReviewDataLoader(root / "POI").load_poi_data(),
    }
    images = pd.DataFrame(collect_bsv_image_rows(root / "BSV"), columns=["image_name", "image_path"])
    return import_layers(area, layers, images)


def read_layer(area, layer, *, source_file=None):
    import geopandas as gpd
    from sqlalchemy import text

    schema = _identifier(_schema(area))
    engine = _engine()
    try:
        with engine.connect() as conn:
            where = " WHERE rcpp_source_file=:source_file" if source_file is not None else ""
            frame = gpd.read_postgis(text(f"SELECT * FROM {schema}.{_identifier(layer)}{where} ORDER BY _source_order"),
                                     conn, geom_col="geom", params={"source_file": source_file} if where else None)
    finally:
        engine.dispose()
    if source_file is not None and frame.empty:
        raise ValueError(f"研究区 {area} 的 PostGIS 图层没有道路源文件 {source_file}")
    if source_file is not None:
        frame = frame.to_crs(frame["rcpp_source_crs"].iloc[0])
    return frame.drop(columns=["_source_order", "rcpp_source_file", "rcpp_source_crs"],
                      errors="ignore").rename_geometry("geometry")


def image_rows(area, layer="bsv_image"):
    from sqlalchemy import text

    engine = _engine()
    try:
        with engine.connect() as conn:
            return conn.execute(text(f"SELECT image_name,image_path FROM {_identifier(_schema(area))}."
                                     f"{_identifier(layer)}")).fetchall()
    finally:
        engine.dispose()


def source_revision(area):
    from sqlalchemy import text

    engine = _engine()
    try:
        with engine.connect() as conn:
            return str(conn.execute(text(
                f"SELECT imported_at FROM {_identifier(_schema(area))}.source_revision")).scalar_one())
    finally:
        engine.dispose()


def register_sites(area, repository):
    from collections import defaultdict

    matching = defaultdict(list)
    for name, path in image_rows(area):
        matching[str(name).casefold()].append(path)
    sites = read_layer(area, "rps").to_crs(4326)
    rows = []
    for row in sites.itertuples():
        point = row.geometry.geoms[0] if row.geometry.geom_type == "MultiPoint" else row.geometry
        images = matching[str(row.Pic).casefold()]
        rows.append({"rps_id": row.rcpp_rps_id, "coordinates": [point.x, point.y],
                     "street_name": row.name, "source_images": images if len(images) == 1 else []})
    if len({r["rps_id"] for r in rows}) != len(rows):
        raise ValueError("空间图层中的车位标识重复")
    repository.upsert_rps(area, rows)
    return len(rows)
