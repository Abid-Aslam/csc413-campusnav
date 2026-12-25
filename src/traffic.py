"""SYNTHETIC travel times.

No public travel-time records exist for these roads, so observations are
simulated. The speeds, peaks and delays below are our assumptions, not
measurements. The regression model never sees these formulas or the hidden
per-road factor; it only sees the generated observations.
"""
import math

import numpy as np
import pandas as pd

#            free-flow km/h, rush-hour slowdown, junction delay (s)
ROADS = {
    "primary":      (55, 0.55, 9.0),
    "secondary":    (45, 0.50, 8.0),
    "tertiary":     (36, 0.40, 6.0),
    "unclassified": (28, 0.25, 4.0),
    "residential":  (22, 0.15, 3.0),
}
ROAD_TYPES = list(ROADS)
SEED = 413


def rush(hour, weekend):
    """0 = empty roads, 1 = worst congestion. Peaks near 08:30 and 18:00."""
    def peak(centre, width):
        gap = min(abs(hour - centre), 24 - abs(hour - centre))
        return math.exp(-0.5 * (gap / width) ** 2)
    level = max(0.9 * peak(8.5, 1.2), peak(18.0, 1.6), 0.45 * peak(13.5, 2.5))
    return level * (0.45 if weekend else 1.0)


def segment_ids(graph):
    """One id per physical road, shared by its two directions."""
    ids = {}
    return np.array([ids.setdefault((min(e.u, e.v), max(e.u, e.v), round(e.length)),
                                    len(ids)) for e in graph.edges])


def hidden_factors(graph, seed=SEED):
    """Per-road speed factor (surface, parking...) that no feature explains."""
    segments = segment_ids(graph)
    rng = np.random.default_rng(seed)
    return np.exp(rng.normal(0, 0.12, segments.max() + 1))[segments]


def true_times(graph, hour, weekend, factors):
    """Noise-free seconds for every edge. Used only to generate and to judge."""
    level = rush(hour, weekend)
    out = []
    for e, factor in zip(graph.edges, factors):
        speed, slowdown, delay = ROADS[e.road_type]
        metres_per_s = speed / 3.6 * (1 - slowdown * level) * factor
        out.append(e.length / metres_per_s + delay * (0.5 + level))
    return np.array(out)


def simulate_observations(graph, n=12_000, seed=SEED):
    """n noisy trips over random edges at random times."""
    rng = np.random.default_rng(seed + 1)
    factors, segments = hidden_factors(graph, seed), segment_ids(graph)
    edge = rng.integers(0, len(graph.edges), n)
    hour = np.round(rng.uniform(0, 24, n), 2) % 24
    weekend = rng.random(n) < 2 / 7
    noise = np.exp(rng.normal(0, 0.10, n))
    rows = []
    for i, h, w, z in zip(edge, hour, weekend, noise):
        e = graph.edges[i]
        speed, slowdown, delay = ROADS[e.road_type]
        level = rush(h, w)
        seconds = (e.length / (speed / 3.6 * (1 - slowdown * level) * factors[i])
                   + delay * (0.5 + level)) * z
        rows.append((segments[i], e.length, e.road_type, h, int(w), round(seconds, 2)))
    return pd.DataFrame(rows, columns=["segment", "length_m", "road_type", "hour",
                                       "weekend", "time_s"])
