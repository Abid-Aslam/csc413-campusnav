"""Road graph loaded from two CSV files (see scripts/build_graph.py)."""
import csv
import json
import math
from collections import namedtuple
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EARTH_RADIUS_M = 6_371_009  # the radius OSMnx uses for edge lengths

Edge = namedtuple("Edge", "u v length road_type name shape")


def haversine(a, b):
    """Great-circle distance in metres between two (lat, lon) points."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))


class RoadGraph:
    """Directed graph. Costs live outside it, as a list with one value per edge."""

    def __init__(self, coords, edges):
        self.coords = coords            # node id -> (lat, lon)
        self.edges = edges              # list of Edge; the position is the edge id
        self.out = {n: [] for n in coords}   # node -> [(neighbour, edge id)]
        self.into = {n: [] for n in coords}  # the same, reversed
        for i, e in enumerate(edges):
            self.out[e.u].append((e.v, i))
            self.into[e.v].append((e.u, i))

    @classmethod
    def load(cls, folder=DATA_DIR):
        folder = Path(folder)
        with open(folder / "nodes.csv", encoding="utf-8") as f:
            coords = {int(r["id"]): (float(r["lat"]), float(r["lon"]))
                      for r in csv.DictReader(f)}
        with open(folder / "edges.csv", encoding="utf-8") as f:
            edges = [Edge(int(r["u"]), int(r["v"]), float(r["length_m"]),
                          r["road_type"], r["name"], json.loads(r["shape"]))
                     for r in csv.DictReader(f)]
        return cls(coords, edges)

    def nearest_node(self, point):
        return min(self.coords, key=lambda n: haversine(point, self.coords[n]))

    def max_speed(self, costs):
        """Fastest straight-line progress (m per cost unit) of any single edge.

        haversine / max_speed never overestimates the remaining cost, whatever
        the regression model predicts, so A* stays admissible and consistent.
        """
        return max(haversine(self.coords[e.u], self.coords[e.v]) / c
                   for e, c in zip(self.edges, costs))
