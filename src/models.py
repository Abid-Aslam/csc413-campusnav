"""Regression models that predict edge travel time in seconds."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .traffic import ROAD_TYPES

SPEED_LIMIT_MS = 80 / 3.6  # no edge may be predicted faster than 80 km/h


def features(df):
    """Length, daily cycle, weekend flag and one-hot road type.

    Hour is encoded with sines and cosines so 23:59 and 00:00 are neighbours;
    the second and third harmonics allow several peaks per day.
    """
    angle = 2 * np.pi * df["hour"].to_numpy(float) / 24
    columns = [df["length_m"].to_numpy(float) / 1000, df["weekend"].to_numpy(float)]
    for k in (1, 2, 3):
        columns += [np.sin(k * angle), np.cos(k * angle)]
    road = df["road_type"].to_numpy()
    columns += [(road == t).astype(float) for t in ROAD_TYPES[:-1]]
    return np.column_stack(columns)


def make_model(degree, alpha=1.0):
    """Degree 1 is linear regression; 2 and 3 add products of the features.

    The small ridge penalty keeps the many correlated product terms stable.
    """
    return make_pipeline(PolynomialFeatures(degree, include_bias=False),
                         StandardScaler(), Ridge(alpha=alpha))


def fit(df, degree):
    return make_model(degree).fit(features(df), df["time_s"])


def predict(model, df):
    """Predicted seconds, never faster than the speed limit (so always > 0)."""
    floor = df["length_m"].to_numpy(float) / SPEED_LIMIT_MS
    return np.maximum(model.predict(features(df)), floor)


def edge_table(graph, hour, weekend):
    return pd.DataFrame({"length_m": [e.length for e in graph.edges],
                         "road_type": [e.road_type for e in graph.edges],
                         "hour": float(hour), "weekend": int(weekend)})


def edge_costs(model, graph, hour, weekend):
    """One predicted travel time per edge: the costs given to the search."""
    return predict(model, edge_table(graph, hour, weekend)).tolist()
