import numpy as np

from src.graph import RoadGraph
from src.models import SPEED_LIMIT_MS, edge_costs, fit
from src.traffic import rush, simulate_observations


def test_observations_are_reproducible():
    graph = RoadGraph.load()
    a, b = (simulate_observations(graph, 200) for _ in range(2))
    assert a.equals(b) and (a.time_s > 0).all()


def test_predicted_costs_are_positive_and_below_speed_limit():
    graph = RoadGraph.load()
    model = fit(simulate_observations(graph, 2000), 1)  # weakest model
    lengths = np.array([e.length for e in graph.edges])
    for hour in (0, 8.5, 18):
        costs = np.array(edge_costs(model, graph, hour, False))
        assert (costs > 0).all()
        assert (lengths / costs <= SPEED_LIMIT_MS + 1e-9).all()


def test_rush_hour_is_worse_than_night_and_weekend():
    assert rush(18, False) > rush(18, True) > rush(3, False)
