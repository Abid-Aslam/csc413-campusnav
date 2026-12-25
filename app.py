"""CampusNav web app:  streamlit run app.py"""
import csv
import time
from datetime import time as clock, timedelta
from pathlib import Path

import folium
import joblib
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.graph import RoadGraph, haversine
from src.models import edge_costs, fit
from src.search import astar, bfs, bidirectional_ucs, dfs, ucs
from src.traffic import simulate_observations

ROOT = Path(__file__).resolve().parent
# Colour and dash pattern both differ, so routes can be told apart without colour.
STYLES = {
    "A*": ("#1457c4", None),
    "UCS": ("#c2410c", "10 8"),
    "BFS": ("#15803d", "3 8"),
    "DFS": ("#7e22ce", "14 6 3 6"),
    "Bidirectional UCS": ("#0f766e", "6 6"),
}
CLICKED = "Point chosen on the map"
MAX_SNAP_M = 500

st.set_page_config(page_title="CampusNav", page_icon="🧭", layout="wide")


@st.cache_resource
def load():
    graph = RoadGraph.load()
    try:
        model = joblib.load(ROOT / "data" / "model.joblib")
    except Exception:  # e.g. saved by another scikit-learn version: train again
        model = fit(simulate_observations(graph), 2)
    with open(ROOT / "data" / "places.csv", encoding="utf-8") as f:
        places = {r["name"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)}
    return graph, model, places


@st.cache_data
def costs_for(hour, weekend):
    graph, model, _ = load()
    costs = edge_costs(model, graph, hour, weekend)
    return costs, graph.max_speed(costs)


def run(name, costs, speed, weight, start, goal):
    graph = load()[0]
    began = time.perf_counter()
    if name == "A*":
        result = astar(graph, costs, start, goal, weight, speed)
    else:
        search = {"UCS": ucs, "BFS": bfs, "DFS": dfs, "Bidirectional UCS": bidirectional_ucs}[name]
        result = search(graph, costs, start, goal)
    return result, (time.perf_counter() - began) * 1000


def route_line(graph, result):
    return [p for i in result.path_edges for p in graph.edges[i].shape]


def directions(graph, result, costs):
    """Join consecutive edges of the same road into one step."""
    steps = []
    for i in result.path_edges:
        e = graph.edges[i]
        name = e.name or f"Unnamed {e.road_type} road"
        if not steps or steps[-1][0] != name:
            steps.append([name, 0.0, 0.0])
        steps[-1][1] += e.length
        steps[-1][2] += costs[i]
    return pd.DataFrame([(n, f"{m:,.0f} m", f"{s / 60:.1f} min") for n, m, s in steps],
                        columns=["Road", "Distance", "Time"])


def draw(graph, start, goal, results, explored):
    points = [graph.coords[start], graph.coords[goal]]
    m = folium.Map(points[0], zoom_start=14, tiles="OpenStreetMap")
    all_lats, all_lons = zip(*graph.coords.values())
    folium.Rectangle([(min(all_lats), min(all_lons)), (max(all_lats), max(all_lons))],
                     color="#475569", weight=2, dash_array="6 6", fill=False,
                     interactive=False).add_to(m)
    if explored:
        for n in explored.order:
            folium.CircleMarker(graph.coords[n], radius=2, weight=0, fill=True,
                                fill_color="#475569", fill_opacity=0.55).add_to(m)
    for name, (result, _) in results.items():
        colour, dash = STYLES[name]
        line = route_line(graph, result)
        if line:
            points += line
            folium.PolyLine(line, color=colour, weight=6, opacity=0.85, dash_array=dash,
                            tooltip=f"{name}: {result.cost / 60:.1f} min").add_to(m)
    folium.Marker(points[0], tooltip="Start", icon=folium.Icon("green", "play")).add_to(m)
    folium.Marker(points[1], tooltip="Destination", icon=folium.Icon("red", "flag")).add_to(m)
    lats, lons = zip(*points)
    m.fit_bounds([(min(lats), min(lons)), (max(lats), max(lons))], padding=(30, 30))
    return m


graph, model, places = load()
state = st.session_state
state.setdefault("click", {})

st.title("CampusNav")
st.write("Find the quickest drive around IoBM, Korangi, and see how each search algorithm gets there.")


def pick(label, key, default):
    options = ([CLICKED] if key in state.click else []) + list(places)
    if state.get(key) not in options:
        state[key] = default
    name = st.selectbox(label, options, key=key)
    return state.click[key] if name == CLICKED else places[name]


names = list(places)
home = "Institute of Business Management" if "Institute of Business Management" in places else names[0]
far = max(names, key=lambda n: haversine(places[home], places[n]))

with st.sidebar:
    if "pending" in state:  # a map click from the previous run
        key, point = state.pop("pending")
        state.click[key] = point
        state[key] = CLICKED
    start_at = pick("Start", "start", home)
    goal_at = pick("Destination", "goal", far)
    target = st.radio("Clicking the map sets the", ["Start", "Destination"], index=1, horizontal=True)
    st.divider()
    day = st.radio("Day", ["Weekday", "Weekend"], horizontal=True)
    leave = st.slider("Leaving at", clock(0, 0), clock(23, 30), clock(8, 30),
                      timedelta(minutes=30), format="HH:mm")
    hour = leave.hour + leave.minute / 60
    st.divider()
    chosen = st.multiselect("Algorithms", list(STYLES), ["A*", "BFS"])
    weight = st.slider("A* heuristic weight", 1.0, 5.0, 1.0, 0.5,
                       help="1 guarantees the quickest route. Higher values search less "
                            "but the route may be slower.")
    show = st.selectbox("Show nodes explored by", ["Nobody", *chosen])

if not chosen:
    st.info("Choose at least one algorithm in the sidebar.")
    st.stop()

start, goal = graph.nearest_node(start_at), graph.nearest_node(goal_at)
if start == goal:
    st.warning("Start and destination are at the same junction. Choose two places further apart.")
    st.stop()

costs, speed = costs_for(hour, day == "Weekend")
results = {name: run(name, costs, speed, weight, start, goal) for name in chosen}
quickest = ucs(graph, costs, start, goal)
best = min(results, key=lambda n: results[n][0].cost)

a, b, c = st.columns(3)
a.metric("Quickest time shown", f"{results[best][0].cost / 60:.1f} min", help=f"Found by {best}")
b.metric("Distance", f"{sum(graph.edges[i].length for i in results[best][0].path_edges) / 1000:.2f} km")
c.metric("Junctions explored", f"{results[best][0].expanded:,}", help=f"By {best}")

if state.pop("outside", False):
    st.warning("That point is outside the mapped area. Click a road inside the dashed box.")

explored = results[show][0] if show in results else None
event = st_folium(draw(graph, start, goal, results, explored), height=520,
                  use_container_width=True, returned_objects=["last_clicked"], key="map")
click = event and event.get("last_clicked")
if click and click != state.get("last_click"):
    state.last_click = click
    point = (click["lat"], click["lng"])
    if haversine(point, graph.coords[graph.nearest_node(point)]) > MAX_SNAP_M:
        state.outside = True
    else:
        state.pending = ("start" if target == "Start" else "goal", point)
    st.rerun()

st.subheader("Comparison")
st.dataframe(pd.DataFrame([{
    "Algorithm": f"A* (w={weight:g})" if n == "A*" else n,
    "Travel time (min)": round(r.cost / 60, 2),
    "Slower than best (%)": round(100 * (r.cost / quickest.cost - 1), 1),
    "Distance (km)": round(sum(graph.edges[i].length for i in r.path_edges) / 1000, 2),
    "Road segments": len(r.path_edges),
    "Nodes expanded": r.expanded,
    "Runtime (ms)": round(ms, 2)} for n, (r, ms) in results.items()]),
    hide_index=True, width="stretch")

with st.expander(f"Directions ({best})"):
    st.dataframe(directions(graph, results[best][0], costs), hide_index=True, width="stretch")

st.caption("Travel times come from a regression model trained on simulated traffic, not on live or "
           "recorded data, so do not rely on them for real trips. Map data © OpenStreetMap contributors (ODbL).")
