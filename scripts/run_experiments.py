"""Reproduce every number, table and figure:  python scripts/run_experiments.py

Writes results/*.csv, results/summary.json, results/fig_*.png and data/model.joblib.
Everything is seeded; only runtimes change from machine to machine.
"""
import gc
import json
import platform
import random
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.graph import RoadGraph, haversine
from src.models import edge_costs, edge_table, features, fit, make_model, predict
from src.search import astar, bfs, bidirectional_ucs, dfs, ucs
from src.traffic import SEED, hidden_factors, simulate_observations, true_times

OUT = ROOT / "results"
SEEDS, PAIRS, REPEATS = [0, 1, 2, 3, 4], 40, 3
WEIGHTS = [1, 1.5, 2, 3, 5]
RUSH, NIGHT = (8.5, False), (3.0, False)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9,
                     "figure.dpi": 300, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})


def save(name, table):
    table.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n{name}\n{table.round(3).to_string(index=False)}")


def seed_stats(rows, by):
    """Mean over the pairs of each seed, then mean and std over the seeds."""
    per_seed = rows.groupby([by, "seed"], sort=False).mean(numeric_only=True)
    grouped = per_seed.groupby(level=0, sort=False)
    return grouped.mean().join(grouped.std().add_suffix("_std")).reset_index()


# ---------------------------------------------------------------- regression
def compare_models(obs):
    def baseline(train, test):  # one average speed for every road and hour
        return test.length_m * (train.time_s.sum() / train.length_m.sum())

    rows, errors = [], None
    for seed in SEEDS:  # a road never appears in both train and test
        split = GroupShuffleSplit(1, test_size=0.3, random_state=seed)
        a, b = next(split.split(obs, groups=obs.segment))
        train, test = obs.iloc[a], obs.iloc[b]
        guesses = {"Average speed": baseline(train, test)}
        for degree, name in ((1, "Linear"), (2, "Polynomial (2)"), (3, "Polynomial (3)")):
            guesses[name] = predict(fit(train, degree), test)
        for name, guess in guesses.items():
            rows.append((name, seed, root_mean_squared_error(test.time_s, guess),
                         mean_absolute_error(test.time_s, guess), r2_score(test.time_s, guess)))
        if seed == 0:
            errors = test.assign(**{n: np.asarray(g) for n, g in guesses.items()})
            first_train = train
    rows = pd.DataFrame(rows, columns=["model", "seed", "rmse", "mae", "r2"])
    save("models", seed_stats(rows, "model"))

    # Model choice uses cross-validation inside the training part only.
    cv = []
    for degree in (1, 2, 3):
        scores = [root_mean_squared_error(
            first_train.time_s.iloc[v],
            make_model(degree).fit(features(first_train.iloc[t]), first_train.time_s.iloc[t])
            .predict(features(first_train.iloc[v])))
            for t, v in GroupKFold(5).split(first_train, groups=first_train.segment)]
        cv.append((degree, np.mean(scores), np.std(scores, ddof=1)))
    cv = pd.DataFrame(cv, columns=["degree", "cv_rmse", "cv_rmse_std"])
    save("model_selection", cv)

    bands = pd.cut(errors.length_m, [0, 50, 100, 200, 5000],
                   labels=["<50 m", "50-100 m", "100-200 m", ">200 m"])
    save("error_by_length", pd.DataFrame(
        [(b, len(g), *(root_mean_squared_error(g.time_s, g[n])
                       for n in ("Average speed", "Linear", "Polynomial (2)", "Polynomial (3)")))
         for b, g in errors.groupby(bands, observed=True)],
        columns=["length", "n", "average_speed", "linear", "poly2", "poly3"]))
    return first_train, int(cv.degree[cv.cv_rmse.idxmin()])


# -------------------------------------------------------------------- search
def random_pairs(graph, seed):
    """Pairs at least 500 m apart, so that no trip is trivial."""
    rng, nodes, out = random.Random(seed), sorted(graph.coords), []
    while len(out) < PAIRS:
        s, t = rng.sample(nodes, 2)
        if haversine(graph.coords[s], graph.coords[t]) >= 500:
            out.append((s, t))
    return out


def measure(search, graph, costs, s, t):
    """Search result, median runtime (ms) and peak extra memory (KB)."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        search(graph, costs, s, t)
        times.append((time.perf_counter() - start) * 1000)
    tracemalloc.start()         # separate run: tracing slows Python down
    result = search(graph, costs, s, t)
    peak = tracemalloc.get_traced_memory()[1] / 1024
    tracemalloc.stop()
    return result, float(np.median(times)), peak


def compare_searches(graph, costs, methods, resources=True):
    """resources=False skips the slower runtime and memory measurements."""
    rows = []
    gc.disable()
    for seed in SEEDS:
        for s, t in random_pairs(graph, seed):
            best = ucs(graph, costs, s, t).cost
            for name, search in methods.items():
                r, ms, kb = (measure(search, graph, costs, s, t) if resources
                             else (search(graph, costs, s, t), np.nan, np.nan))
                rows.append(dict(method=name, seed=seed, cost=r.cost,
                                 excess_pct=100 * (r.cost / best - 1),
                                 optimal_pct=100 * (r.cost <= best * (1 + 1e-9)),
                                 expanded=r.expanded, runtime_ms=ms, memory_kb=kb,
                                 max_frontier=r.max_frontier, worst_ratio=r.cost / best))
    gc.enable()
    rows = pd.DataFrame(rows)
    table = seed_stats(rows, "method")
    worst = rows.groupby("method").worst_ratio.max()
    table["worst_ratio"] = table.method.map(worst)
    return table.drop(columns="worst_ratio_std"), rows


def weighted(graph, costs):
    speed = graph.max_speed(costs)
    return {f"w={w}": (lambda g, c, s, t, w=w: astar(g, c, s, t, w, speed)) for w in WEIGHTS}


def all_pairs(graph):
    return [(seed, s, t) for seed in SEEDS for s, t in random_pairs(graph, seed)]


def rush_vs_night(graph, model):
    day, night = (edge_costs(model, graph, *when) for when in (RUSH, NIGHT))
    rows = []
    for seed, s, t in all_pairs(graph):
        a, b = ucs(graph, day, s, t), ucs(graph, night, s, t)
        stale = sum(day[i] for i in b.path_edges)  # night route driven at 08:30
        rows.append(dict(period="all", seed=seed, rush_min=a.cost / 60, night_min=b.cost / 60,
                         slower_pct=100 * (a.cost / b.cost - 1),
                         route_changed_pct=100 * (a.path_edges != b.path_edges),
                         stale_route_penalty_pct=100 * (stale / a.cost - 1)))
    return seed_stats(pd.DataFrame(rows), "period").drop(columns="period")


def value_of_learning(graph, train, best_degree):
    """Plan with each cost model, then judge the routes by the simulator's truth."""
    truth = true_times(graph, *RUSH, hidden_factors(graph)).tolist()
    pace = train.time_s.sum() / train.length_m.sum()
    plans = {"Distance only": [e.length * pace for e in graph.edges]}
    for degree in (1, 2, 3):
        name = "Linear" if degree == 1 else f"Polynomial ({degree})"
        plans[name] = edge_costs(fit(train, degree), graph, *RUSH)
    rows = []
    for seed, s, t in all_pairs(graph):
        best = ucs(graph, truth, s, t).cost
        for name, costs in plans.items():
            r = ucs(graph, costs, s, t)
            actual = sum(truth[i] for i in r.path_edges)
            rows.append(dict(costs=name, seed=seed, actual_min=actual / 60,
                             excess_pct=100 * (actual / best - 1),
                             eta_error_pct=100 * abs(r.cost / actual - 1)))
    return seed_stats(pd.DataFrame(rows), "costs")


def heuristic_strength(graph, time_costs):
    """Why A* saves less on time than on distance."""
    rows = []
    for name, costs in (("distance", [e.length for e in graph.edges]),
                        ("predicted time", time_costs)):
        speed = graph.max_speed(costs)
        for seed, s, t in all_pairs(graph):
            u, a = ucs(graph, costs, s, t), astar(graph, costs, s, t, 1, speed)
            h = haversine(graph.coords[s], graph.coords[t]) / speed
            rows.append(dict(costs=name, seed=seed, h_over_true=h / u.cost, ucs=u.expanded,
                             astar=a.expanded, saving_pct=100 * (1 - a.expanded / u.expanded)))
    return seed_stats(pd.DataFrame(rows), "costs")


# ------------------------------------------------------------------- figures
def figures(graph, model, searches, sweep):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    names, y = searches.method, np.arange(len(searches))
    ax.barh(y, searches.expanded, xerr=searches.expanded_std, color="0.75", edgecolor="black",
            hatch="//", height=0.6, error_kw=dict(lw=0.8, capsize=2))
    for i, row in searches.iterrows():
        ax.text(row.expanded + row.expanded_std + 25, i, f"{row.expanded:.0f}", va="center")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Nodes expanded per search (mean, lower is better)")
    ax.set_xlim(0, (searches.expanded + searches.expanded_std).max() * 1.2)
    fig.savefig(OUT / "fig_expanded.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(WEIGHTS, sweep.expanded, "ko-", label="Nodes expanded (left)")
    ax.set(xlabel="Heuristic weight w", ylabel="Nodes expanded", ylim=0)
    right = ax.twinx()
    right.spines["right"].set_visible(True)
    right.plot(WEIGHTS, sweep.excess_pct, "s--", color="0.45", label="Extra travel time (right)")
    right.set_ylabel("Extra travel time (%)")
    right.set_ylim(0)
    lines = ax.get_lines() + right.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 1.25), fontsize=8)
    fig.savefig(OUT / "fig_weighted.png")

    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    hours = np.arange(0, 24.01, 0.25)
    for kind, style in (("primary", "-"), ("tertiary", "--"), ("residential", ":")):
        edge = pd.DataFrame({"length_m": 200.0, "road_type": kind, "hour": hours, "weekend": 0})
        ax.plot(hours, predict(model, edge), "k" + style, label=kind.capitalize())
    ax.set(xlabel="Hour of day (weekday)", ylabel="Predicted time for 200 m (s)",
           xticks=range(0, 25, 4), ylim=0)
    ax.legend(frameon=False, ncols=3, loc="lower center", fontsize=8)
    fig.savefig(OUT / "fig_daily.png")
    plt.close("all")


def main():
    OUT.mkdir(exist_ok=True)
    graph = RoadGraph.load()
    obs = simulate_observations(graph)
    obs.to_csv(ROOT / "data" / "observations.csv", index=False)
    train, degree = compare_models(obs)
    model = fit(train, degree)
    joblib.dump(model, ROOT / "data" / "model.joblib", compress=3)

    costs = edge_costs(model, graph, *RUSH)
    speed = graph.max_speed(costs)
    methods = {"BFS": bfs, "DFS": dfs, "UCS": ucs,
               "A* (w=1)": lambda g, c, s, t: astar(g, c, s, t, 1, speed),
               "Bidirectional UCS": bidirectional_ucs}
    searches, _ = compare_searches(graph, costs, methods)
    save("search", searches)
    sweep, _ = compare_searches(graph, costs, weighted(graph, costs), resources=False)
    sweep = sweep.dropna(axis=1, how="all")
    save("weighted_astar", sweep)
    save("rush_vs_night", rush_vs_night(graph, model))
    save("value_of_learning", value_of_learning(graph, train, degree))
    save("heuristic", heuristic_strength(graph, costs))
    figures(graph, model, searches, sweep)

    table = edge_table(graph, *RUSH)
    floored = np.mean(model.predict(features(table)) < np.asarray(costs) - 1e-9)
    info = dict(nodes=len(graph.coords), edges=len(graph.edges),
                road_km=sum(e.length for e in graph.edges) / 1000,
                road_types=pd.Series([e.road_type for e in graph.edges]).value_counts().to_dict(),
                observations=len(obs), chosen_degree=degree,
                max_speed_kmh=speed * 3.6,
                mean_speed_kmh=3.6 * sum(e.length for e in graph.edges) / sum(costs),
                floored_edges_pct=100 * float(floored), pairs=PAIRS * len(SEEDS), seed=SEED,
                python=platform.python_version(), machine=platform.processor())
    (OUT / "summary.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
