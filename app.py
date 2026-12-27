"""CampusNav web app:  streamlit run app.py"""
import csv
import time
from datetime import time as clock, timedelta
from html import escape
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
ABOUT = {
    "A*": "Best-first search guided by the straight-line distance to the goal. Quickest route when the weight is 1.",
    "UCS": "Always expands the cheapest road so far. Always finds the quickest route.",
    "BFS": "Finds the route with the fewest road segments and ignores travel time.",
    "DFS": "Follows one path as deep as it can. Its routes are usually very long.",
    "Bidirectional UCS": "Runs UCS from both ends until they meet. Always finds the quickest route.",
}
CSS = """<style>
.block-container {padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1400px}
.routes {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .6rem}
.route {border: 1px solid #d3dfdc; border-radius: .5rem; padding: .55rem .8rem; line-height: 1.35}
.route i {display: block; width: 64px; height: 5px; margin: .2rem 0 .4rem}
h1 {padding-top: 0 !important}
.route b {font-size: 1.05rem}
.route small {color: #48625c; font-size: .85rem}
@media (max-width: 640px) {
  .st-key-summary [data-testid="stHorizontalBlock"] {gap: .5rem}
  .st-key-summary [data-testid="stColumn"] {min-width: 0 !important; flex: 1 1 0 !important}
  [data-testid="stMetric"] > div {padding: .5rem .7rem !important}
  [data-testid="stMetricValue"] {font-size: 1.25rem}
}
</style>"""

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


def line_sample(colour, dash):
    """CSS background that repeats the dash pattern of a route on the map."""
    if not dash:
        return colour
    stops, at = [], 0
    for i, size in enumerate(map(int, dash.split())):
        stops.append(f"{'transparent' if i % 2 else colour} {at}px {at + size}px")
        at += size
    return f"repeating-linear-gradient(90deg, {', '.join(stops)})"


def route_cards(results, quickest):
    """One card per algorithm. The line sample is also the map legend."""
    cards = []
    for name, (result, _) in results.items():
        colour, dash = STYLES[name]
        extra = 100 * (result.cost / quickest - 1)
        note = "Quickest route" if extra < 0.05 else f"{extra:,.1f}% slower than the quickest"
        cards.append(
            f'<div class="route"><i style="background: {line_sample(colour, dash)}"></i>'
            f'{escape(name)}<br><b>{result.cost / 60:.1f} min</b><br><small>{note}</small></div>')
    return f'<div class="routes">{"".join(cards)}</div>'


def pin(letter, colour):
    return folium.DivIcon(icon_size=(30, 30), icon_anchor=(15, 15), html=(
        f'<div style="width:30px;height:30px;border-radius:50%;background:{colour};color:#fff;'
        'border:3px solid #fff;box-sizing:border-box;box-shadow:0 1px 5px #0008;text-align:center;'
        f'font:bold 14px/24px sans-serif">{letter}</div>'))


def draw(graph, start, goal, results, explored):
    points = [graph.coords[start], graph.coords[goal]]
    m = folium.Map(points[0], zoom_start=14, tiles="OpenStreetMap", prefer_canvas=True)
    # Pale map tiles, so that the routes stand out.
    m.get_root().header.add_child(folium.Element(
        "<style>.leaflet-tile-pane {filter: grayscale(.6) contrast(.8) brightness(1.15)}</style>"))
    all_lats, all_lons = zip(*graph.coords.values())
    folium.Rectangle([(min(all_lats), min(all_lons)), (max(all_lats), max(all_lons))],
                     color="#475569", weight=2, dash_array="6 6", fill=False,
                     interactive=False).add_to(m)
    if explored:
        # One layer for all junctions: adding thousands of separate markers is slow.
        dots = [(graph.coords[n][1], graph.coords[n][0]) for n in explored.order]
        folium.GeoJson({"type": "Feature", "properties": {}, "geometry": {"type": "MultiPoint", "coordinates": dots}},
                       marker=folium.CircleMarker(radius=2, weight=0, fill=True, fill_color="#475569",
                                                  fill_opacity=0.55), interactive=False).add_to(m)
    # Slowest first, so that the best route is drawn on top.
    for name, (result, _) in sorted(results.items(), key=lambda r: -r[1][0].cost):
        colour, dash = STYLES[name]
        line = route_line(graph, result)
        if line:
            points += line
            folium.PolyLine(line, color=colour, weight=6, opacity=0.85, dash_array=dash,
                            tooltip=f"{name}: {result.cost / 60:.1f} min").add_to(m)
    folium.Marker(points[0], tooltip="Start", icon=pin("A", "#0f5c4d")).add_to(m)
    folium.Marker(points[1], tooltip="Destination", icon=pin("B", "#b42318")).add_to(m)
    lats, lons = zip(*points)
    m.fit_bounds([(min(lats), min(lons)), (max(lats), max(lons))], padding=(30, 30))
    return m


graph, model, places = load()
state = st.session_state
state.setdefault("click", {})

st.html(CSS)
st.title("CampusNav", anchor=False)
st.write("Find the quickest drive around IoBM, Korangi, and see how each search algorithm gets there.")


def pick(label, key, default):
    options = ([CLICKED] if key in state.click else []) + list(places)
    if state.get(key) not in options:
        state[key] = default
    name = st.selectbox(label, options, key=key)
    return state.click[key] if name == CLICKED else places[name]


def swap():
    state.start, state.goal = state.goal, state.start
    swapped = {"start": "goal", "goal": "start"}
    state.click = {swapped[k]: point for k, point in state.click.items()}


names = list(places)
home = "Institute of Business Management" if "Institute of Business Management" in places else names[0]
far = max(names, key=lambda n: haversine(places[home], places[n]))
if "pending" in state:  # a map click from the previous run
    key, point = state.pop("pending")
    state.click[key] = point
    state[key] = CLICKED

controls, main = st.columns([1, 2.6], gap="medium")

with controls, st.container(border=True):
    start_at = pick("Start (A)", "start", home)
    goal_at = pick("Destination (B)", "goal", far)
    st.button("Swap start and destination", icon=":material/swap_vert:", on_click=swap, width="stretch")
    day = st.segmented_control("Day", ["Weekday", "Weekend"], default="Weekday", required=True,
                               key="day", width="stretch")
    leave = st.slider("Leaving at", clock(0, 0), clock(23, 30), clock(8, 30),
                      timedelta(minutes=30), format="HH:mm", key="leave")
    hour = leave.hour + leave.minute / 60
    picked = st.pills("Algorithms to compare", list(STYLES), selection_mode="multi",
                      default=["A*", "BFS"], key="algorithms")
    chosen = [name for name in STYLES if name in picked]
    with st.expander("More options"):
        weight = st.slider("A* heuristic weight", 1.0, 5.0, 1.0, 0.5, key="weight", disabled="A*" not in chosen,
                           help="1 guarantees the quickest route. Higher values search less "
                                "but the route may be slower.")
        show = st.selectbox("Show junctions explored by", ["None", *chosen], key="show")

if not chosen:
    main.info("Choose at least one algorithm to see a route.")
    st.stop()

start, goal = graph.nearest_node(start_at), graph.nearest_node(goal_at)
if start == goal:
    main.warning("Start and destination are at the same junction. Choose two places further apart.")
    st.stop()

costs, speed = costs_for(hour, day == "Weekend")
results = {name: run(name, costs, speed, weight, start, goal) for name in chosen}
quickest = ucs(graph, costs, start, goal)
best = min(results, key=lambda n: results[n][0].cost)
route = results[best][0]
arrive = round(leave.hour * 60 + leave.minute + route.cost / 60) % (24 * 60)

with main:
    a, b, c = st.container(key="summary").columns(3, wrap=False)
    a.metric("Travel time", f"{route.cost / 60:.1f} min", border=True)
    b.metric("Arrive at", f"{arrive // 60:02d}:{arrive % 60:02d}", border=True)
    c.metric("Distance", f"{sum(graph.edges[i].length for i in route.path_edges) / 1000:.2f} km", border=True)
    st.html(route_cards(results, quickest.cost))

    if state.pop("outside", False):
        st.warning("That point is outside the mapped area. Click a road inside the dashed box.")
    target = st.radio("Click the map to set the", ["Start", "Destination"], index=1, horizontal=True, key="target")
    explored = results[show][0] if show in results else None
    event = st_folium(draw(graph, start, goal, results, explored), height=500,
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

    compare, steps, about = st.tabs(["Comparison", "Directions", "How it works"])
    with compare:
        st.dataframe(pd.DataFrame([{
            "Algorithm": f"A* (w={weight:g})" if n == "A*" else n,
            "Travel time (min)": round(r.cost / 60, 2),
            "Slower than best (%)": round(100 * (r.cost / quickest.cost - 1), 1),
            "Distance (km)": round(sum(graph.edges[i].length for i in r.path_edges) / 1000, 2),
            "Road segments": len(r.path_edges),
            "Nodes expanded": r.expanded,
            "Runtime (ms)": round(ms, 2)} for n, (r, ms) in results.items()]),
            hide_index=True, width="stretch", column_config={
                "Algorithm": st.column_config.TextColumn(width="medium"),
                "Nodes expanded": st.column_config.ProgressColumn(
                    format="localized", min_value=0, max_value=len(graph.coords),
                    help=f"Junctions searched, out of {len(graph.coords):,}. Fewer means less work.")})
    with steps:
        st.write(f"Route found by {best}")
        st.dataframe(directions(graph, route, costs), hide_index=True, width="stretch")
    with about:
        st.write("A regression model predicts the time for every road at the chosen hour. "
                 "Each algorithm then searches the same road network with those times.")
        st.markdown("\n".join(f"- **{name.replace('*', chr(92) + '*')}:** {text}" for name, text in ABOUT.items()))

st.caption("Travel times come from a regression model trained on simulated traffic, not on live or "
           "recorded data, so do not rely on them for real trips. Map data © OpenStreetMap contributors (ODbL).")
