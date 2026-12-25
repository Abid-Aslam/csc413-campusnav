"""Create and run notebooks/experiments.ipynb (outputs saved)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

FOLDER = Path(__file__).resolve().parent.parent / "notebooks"
CELLS = [
    "# CampusNav experiments\nRuns the functions of `scripts/run_experiments.py` step by step. "
    "Runtimes differ slightly from the saved tables; everything else is seeded.",
    """import sys; sys.path[:0] = ['..', '../scripts']
%matplotlib inline
import pandas as pd
import run_experiments as ex
from IPython.display import Image, display
graph = ex.RoadGraph.load()
print(len(graph.coords), 'nodes', len(graph.edges), 'edges')""",
    "## 1. Simulated travel times",
    "obs = ex.simulate_observations(graph)\nobs.describe().round(2)",
    "## 2. Linear vs. polynomial regression\nRoads in the test part never appear in training.",
    "train, degree = ex.compare_models(obs)\nmodel = ex.fit(train, degree)\nprint('chosen degree:', degree)",
    "## 3. Search algorithms on predicted 08:30 travel times",
    """costs = ex.edge_costs(model, graph, *ex.RUSH)
speed = graph.max_speed(costs)
methods = {'BFS': ex.bfs, 'DFS': ex.dfs, 'UCS': ex.ucs,
           'A* (w=1)': lambda g, c, s, t: ex.astar(g, c, s, t, 1, speed),
           'Bidirectional UCS': ex.bidirectional_ucs}
searches, rows = ex.compare_searches(graph, costs, methods)
searches.round(2)""",
    "## 4. Weighted A*",
    "sweep, _ = ex.compare_searches(graph, costs, ex.weighted(graph, costs), resources=False)\nsweep.dropna(axis=1).round(2)",
    "## 5. Rush hour, value of the learned costs, heuristic strength",
    """display(ex.rush_vs_night(graph, model).round(2))
display(ex.value_of_learning(graph, train, degree).round(2))
display(ex.heuristic_strength(graph, costs).round(3))""",
    "## 6. Figures used in the paper",
    "for name in ('expanded', 'weighted', 'daily'):\n    display(Image(f'../results/fig_{name}.png', width=480))",
]


def main():
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell(c) if c.startswith("#") else nbf.v4.new_code_cell(c)
                  for c in CELLS]
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(
        book, {"metadata": {"path": str(FOLDER)}})
    nbf.write(book, FOLDER / "experiments.ipynb")


if __name__ == "__main__":
    main()
