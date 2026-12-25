# CampusNav: Smart Route Finder Around IoBM, Karachi

**Live demo:** https://campusnav-iobm.streamlit.app  |  **Demo video:** TODO add the video link

CampusNav finds the quickest drive between two places around the Institute of Business Management
in Korangi, Karachi. It runs our own BFS, DFS, Uniform-Cost Search, A* and bidirectional search on a
real OpenStreetMap road graph (5,038 junctions, 14,538 directed segments). The cost of each
road is a travel time predicted by a regression model from its length, road type, hour and day.

![CampusNav comparing two routes](docs/screenshot.png)

## Team

| Member | Student ID | Role |
|---|---|---|
| Muhammad Abid (leader) | 20251-38125 | TODO |
| Mayuri | 20241-35853 | TODO |

## Install and run

Needs Python 3.13.

```
pip install -r requirements.txt
streamlit run app.py
```

Tests, experiments and the notebook:

```
pip install -r requirements-dev.txt
python -m pytest
python scripts/run_experiments.py
python scripts/build_notebook.py
```

On Windows, keep the project in a short path such as `C:\campusnav`. Long paths make pip fail.

## Data

Roads and places come from OpenStreetMap (ODbL 1.0) and are included in `data/`.
**Travel times are simulated**, because no public records exist for these roads. The assumptions are
in `src/traffic.py`. See `data/README.md` for the columns, a fresh download and using recorded trips.

## Results

200 random trips (5 seeds x 40), weekday 08:30. Costs are predicted travel times.

| Algorithm | Travel time (min) | Slower than optimal (%) | Nodes expanded | Runtime (ms) | Peak memory (KB) |
|---|---|---|---|---|---|
| BFS | 14.0 | 9.0 | 2,539 | 5.3 | 192 |
| DFS | 141.7 | 1,177.7 | 2,630 | 8.0 | 379 |
| UCS | 12.9 | 0.0 | 2,516 | 14.2 | 455 |
| A* (w=1) | 12.9 | 0.0 | 1,657 | 19.1 | 310 |
| Bidirectional UCS | 12.9 | 0.0 | 1,523 | 10.6 | 279 |

Weighted A*:

| Weight | Nodes expanded | Extra time (%) | Optimal routes (%) |
|---|---|---|---|
| w=1 | 1,657 | 0.00 | 100 |
| w=1.5 | 1,281 | 0.02 | 99 |
| w=2 | 922 | 0.27 | 90 |
| w=3 | 468 | 2.51 | 30 |
| w=5 | 183 | 10.73 | 10 |

Regression on roads not seen in training (mean of 5 splits):

| Model | RMSE (s) | MAE (s) | R² |
|---|---|---|---|
| Average speed | 6.31 | 3.03 | 0.626 |
| Linear | 3.76 | 2.16 | 0.866 |
| Polynomial (2) | 2.96 | 1.58 | 0.920 |
| Polynomial (3) | 3.29 | 1.53 | 0.900 |

- UCS, A* and bidirectional UCS always find the optimal route. BFS and DFS do not.
- A* expands fewer nodes than UCS but is not faster here, because it computes a haversine distance
  for every node it adds.
- A weight of 2 removes much of the search for almost no extra travel time.

Full tables with standard deviations are in `results/`.

## Structure

```
app.py               Streamlit app
src/graph.py         road graph, haversine distance, speed bound for the heuristic
src/search.py        BFS, DFS, UCS, weighted A*, bidirectional UCS
src/traffic.py       travel-time simulator
src/models.py        linear and polynomial regression, edge costs
scripts/             map download, experiments, notebook, README and paper tables
notebooks/           experiments with saved outputs
data/  results/      inputs; tables and figures used in the paper
tests/               unit tests, checked against NetworkX, and app tests
docs/                paper, slides, proposal
```

## Deploy

1. Push this folder to a public GitHub repository.
2. On https://share.streamlit.io choose **Create app**, the repository and `app.py`.
3. Under **Advanced settings** choose Python 3.13, then deploy.

## References

1. P. E. Hart, N. J. Nilsson, and B. Raphael, "A formal basis for the heuristic determination of
   minimum cost paths," *IEEE Trans. Syst. Sci. Cybern.*, vol. 4, no. 2, pp. 100-107, 1968.
2. G. Boeing, "OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex
   street networks," *Comput. Environ. Urban Syst.*, vol. 65, pp. 126-139, 2017.
3. S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. Prentice Hall, 2020.

## AI usage

The first version of this code was written with Claude (Anthropic). TODO: describe what the team
changed and how it was checked, matching Appendix C of the paper.

## Licence

Code: MIT (see `LICENSE`). Map data: (c) OpenStreetMap contributors, ODbL 1.0.
