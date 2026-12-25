import random

import networkx as nx  # used only to check our answers
import pytest

from src.graph import Edge, RoadGraph, haversine
from src.search import ALGORITHMS, astar, bidirectional_ucs, ucs


@pytest.fixture(scope="module")
def city():
    return RoadGraph.load()


@pytest.fixture(scope="module")
def time_costs(city):
    """Uneven positive costs, to separate 'cheapest' from 'shortest'."""
    rng = random.Random(1)
    return [e.length / rng.uniform(3, 15) for e in city.edges]


def pairs(graph, n, seed=7):
    rng, nodes = random.Random(seed), sorted(graph.coords)
    return [rng.sample(nodes, 2) for _ in range(n)]


def as_networkx(graph, costs):
    g = nx.DiGraph()
    for e, c in zip(graph.edges, costs):
        if not g.has_edge(e.u, e.v) or c < g[e.u][e.v]["w"]:
            g.add_edge(e.u, e.v, w=c)
    return g


def tiny():
    """Two hops (A-B-D) cost 10; three hops (A-C-E-D) cost 3; Z is isolated."""
    names = dict(A=(0, 0), B=(0, .00001), C=(.00001, 0), E=(.00001, .00001),
                 D=(0, .00002), Z=(1, 1))
    links = [("A", "B", 5), ("B", "D", 5), ("A", "C", 1), ("C", "E", 1), ("E", "D", 1)]
    edges = [Edge(u, v, c, "residential", "", []) for u, v, c in links]
    return RoadGraph(names, edges), [c for *_, c in links]


def test_graph_meets_minimum_size(city):
    assert len(city.coords) >= 100


def test_edges_are_never_shorter_than_the_straight_line(city):
    for e in city.edges:
        assert haversine(city.coords[e.u], city.coords[e.v]) <= e.length + 0.05


def test_optimal_algorithms_match_networkx(city, time_costs):
    reference = as_networkx(city, time_costs)
    for s, t in pairs(city, 40):
        best = nx.dijkstra_path_length(reference, s, t, "w")
        for search in (ucs, astar, bidirectional_ucs):
            assert search(city, time_costs, s, t).cost == pytest.approx(best)


def test_bfs_finds_fewest_edges(city, time_costs):
    reference = as_networkx(city, time_costs)
    for s, t in pairs(city, 20):
        assert (len(ALGORITHMS["BFS"](city, time_costs, s, t).path_edges)
                == nx.shortest_path_length(reference, s, t))


@pytest.mark.parametrize("name", ALGORITHMS)
def test_paths_are_connected_and_priced_correctly(city, time_costs, name):
    for s, t in pairs(city, 10):
        r = ALGORITHMS[name](city, time_costs, s, t)
        assert r.found and r.path[0] == s and r.path[-1] == t
        for u, v, i in zip(r.path, r.path[1:], r.path_edges):
            assert (city.edges[i].u, city.edges[i].v) == (u, v)
        assert r.cost == pytest.approx(sum(time_costs[i] for i in r.path_edges))


def test_heuristic_is_admissible(city, time_costs):
    speed = city.max_speed(time_costs)
    for s, t in pairs(city, 40):
        h = haversine(city.coords[s], city.coords[t]) / speed
        assert h <= ucs(city, time_costs, s, t).cost + 1e-9


@pytest.mark.parametrize("w", [1.5, 2, 5])
def test_weighted_astar_respects_its_bound(city, time_costs, w):
    for s, t in pairs(city, 20):
        best = ucs(city, time_costs, s, t).cost
        assert astar(city, time_costs, s, t, weight=w).cost <= w * best + 1e-9


def test_astar_expands_no_more_than_ucs_overall(city, time_costs):
    sample = pairs(city, 20)
    assert (sum(astar(city, time_costs, s, t).expanded for s, t in sample)
            <= sum(ucs(city, time_costs, s, t).expanded for s, t in sample))


def test_fewest_hops_is_not_cheapest():
    graph, costs = tiny()
    assert ALGORITHMS["BFS"](graph, costs, "A", "D").cost == 10
    for search in (ucs, astar, bidirectional_ucs):
        assert search(graph, costs, "A", "D").cost == 3


@pytest.mark.parametrize("name", ALGORITHMS)
def test_edge_cases(name):
    graph, costs = tiny()
    same = ALGORITHMS[name](graph, costs, "A", "A")
    assert same.found and same.cost == 0 and same.path == ["A"]
    assert not ALGORITHMS[name](graph, costs, "A", "Z").found
