"""Download the drivable roads around IoBM from OpenStreetMap to data/*.csv.

Only needed to refresh the map: pip install osmnx==2.*, then
    python scripts/build_graph.py
Map data (c) OpenStreetMap contributors, ODbL 1.0.
"""
import csv
import json
from pathlib import Path

import osmnx as ox

CENTRE = (24.8124468, 67.1168012)  # "Institute of Business Management" in OSM
RADIUS_M = 3000
DATA = Path(__file__).resolve().parent.parent / "data"
TYPES = {"motorway": "primary", "trunk": "primary", "living_street": "residential"}


def first(value, default=""):
    return value[0] if isinstance(value, list) else (value or default)


def road_type(tag):
    kind = first(tag).replace("_link", "")
    kind = TYPES.get(kind, kind)
    known = ("primary", "secondary", "tertiary", "unclassified", "residential")
    return kind if kind in known else "unclassified"


def main():
    ox.settings.use_cache = False
    g = ox.graph_from_point(CENTRE, dist=RADIUS_M, network_type="drive")
    g = ox.truncate.largest_component(g, strongly=True)  # every pair has a route
    with open(DATA / "nodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "lat", "lon"])
        w.writerows([n, round(d["y"], 7), round(d["x"], 7)] for n, d in g.nodes(data=True))
    kept = 0
    with open(DATA / "edges.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["u", "v", "length_m", "road_type", "name", "shape"])
        for u, v, d in g.edges(data=True):
            if u == v:
                continue
            line = ([[round(y, 6), round(x, 6)] for x, y in d["geometry"].coords]
                    if "geometry" in d else
                    [[round(g.nodes[n]["y"], 6), round(g.nodes[n]["x"], 6)] for n in (u, v)])
            w.writerow([u, v, round(d["length"], 3), road_type(d["highway"]),
                        first(d.get("name")), json.dumps(line, separators=(",", ":"))])
            kept += 1
    print(len(g), "nodes,", kept, "edges")


if __name__ == "__main__":
    main()
