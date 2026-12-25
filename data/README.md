# Data

| File | What it is | Source |
|---|---|---|
| `nodes.csv` | Junctions: OSM id, latitude, longitude | OpenStreetMap, ODbL 1.0 |
| `edges.csv` | Directed road segments: length, road type, name, shape | OpenStreetMap, ODbL 1.0 |
| `places.csv` | Named places for the app's drop-downs | OpenStreetMap, ODbL 1.0 |
| `observations.csv` | 12,000 **simulated** trips over single segments | `src/traffic.py`, seed 413 |
| `model.joblib` | The trained regression model | `scripts/run_experiments.py` |

The full data is small and included. To download a fresh map (results will then change):

    pip install -r requirements-dev.txt
    python scripts/build_graph.py
    python scripts/build_places.py
    python scripts/run_experiments.py

## Using your own recorded travel times

Replace the simulated rows with a CSV that has the same columns: `segment` (any id that is the
same for both directions of a road), `length_m`, `road_type`, `hour` (0-24), `weekend` (0/1) and
`time_s`. Record no names, phone numbers or other personal data, and get consent from the drivers.
