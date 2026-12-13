"""采集电力类 POI，保留百度地点的类别和坐标来源。"""

import argparse
import ast
import csv
import os
from pathlib import Path
from time import sleep

import requests


URL = "https://api.map.baidu.com/place/v2/search"
KEYWORDS = ("变电站", "变电所", "电网设施")
FIELDS = ("uid", "name", "address", "district", "tag", "lat", "lng", "coord_type", "query", "region")


def original_key(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "api_key" for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError("原采集脚本中缺少 api_key")


def search(session, key, region, query):
    for page in range(8):
        params = {"query": query, "region": region, "city_limit": "true", "scope": 2,
                  "ret_coordtype": "gcj02ll", "output": "json", "page_size": 20,
                  "page_num": page, "ak": key}
        try:
            response = session.get(URL, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"百度地点查询失败，{type(exc).__name__}") from None
        if payload.get("status") != 0:
            raise RuntimeError(f"百度地点查询返回状态 {payload.get('status')}")
        results = payload.get("results", [])
        for item in results:
            if item.get("uid") and item.get("location"):
                yield item
        if not results or (page + 1) * 20 >= min(payload.get("total", 0), 150):
            break
        sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, help="从原采集脚本读取百度 AK")
    parser.add_argument("--regions", nargs="+", default=["南京市鼓楼区"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    key = os.environ.get("BAIDU_MAP_AK") or (original_key(args.original) if args.original else None)
    if not key:
        parser.error("请设置 BAIDU_MAP_AK 或指定原采集脚本")
    pois = {}
    with requests.Session() as session:
        for region in args.regions:
            for query in KEYWORDS:
                items = list(search(session, key, region, query))
                print(f"{region} | {query} | {len(items)}")
                for item in items:
                    row = {"uid": item["uid"], "name": item.get("name"), "address": item.get("address"),
                           "district": item.get("area"), "tag": (item.get("detail_info") or {}).get("tag"),
                           "lat": item["location"].get("lat"), "lng": item["location"].get("lng"),
                           "coord_type": "GCJ-02", "query": query, "region": region}
                    pois.setdefault(row["uid"], row)
                sleep(0.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(pois.values())
    print(f"已保存 {len(pois)} 条去重 POI")


if __name__ == "__main__":
    main()
