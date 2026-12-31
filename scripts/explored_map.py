"""Figure: the junctions that UCS and A* expand on one example trip."""
import csv
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.graph import RoadGraph  # noqa: E402
from src.models import edge_costs  # noqa: E402
from src.search import astar, ucs  # noqa: E402

FROM, TO, HOUR = "Institute of Business Management", "Zanib", 8.5


def main():
    graph = RoadGraph.load()
    costs = edge_costs(joblib.load(ROOT / "data" / "model.joblib"), graph, HOUR, False)
    with open(ROOT / "data" / "places.csv", encoding="utf-8") as f:
        places = {r["name"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)}
    start, goal = graph.nearest_node(places[FROM]), graph.nearest_node(places[TO])

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0))
    roads = [[(lon, lat) for lat, lon in e.shape] for e in graph.edges]
    for ax, (name, search) in zip(axes, (("UCS", ucs), ("A*", astar))):
        r = search(graph, costs, start, goal)
        ax.add_collection(LineCollection(roads, colors="0.8", linewidths=0.25))
        lat, lon = zip(*(graph.coords[n] for n in r.order))
        ax.scatter(lon, lat, s=0.8, c="0.35", linewidths=0)
        lat, lon = zip(*(p for i in r.path_edges for p in graph.edges[i].shape))
        ax.plot(lon, lat, c="k", lw=1.6)
        for node, marker in ((start, "o"), (goal, "s")):
            ax.plot(*graph.coords[node][::-1], marker, c="k", mfc="w", ms=5, mew=1.2)
        ax.set_title(f"{name}: {r.expanded:,} expanded", fontsize=9, pad=3)
        ax.set_aspect(1 / 0.907)  # cos(24.8 degrees): equal metres in both directions
        ax.axis("off")
        print(name, r.expanded, round(r.cost / 60, 2), "min")
    fig.subplots_adjust(0, 0, 1, 0.9, wspace=0.04)
    fig.savefig(ROOT / "results" / "fig_explored.png", dpi=400)


main()
