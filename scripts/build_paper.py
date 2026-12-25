"""Fill the course's Word template with this repository's results.

    python scripts/build_paper.py <template.docx> <output.docx>

Tables, figures, the algorithm and the references are filled in from results/.
The prose is deliberately NOT generated: highlighted notes list the facts for
each section, and the team writes the text (Submission Guidelines, Section 12).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from docx import Document
from docx.shared import Pt

from paper_tools import Paper

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
info = json.loads((OUT / "summary.json").read_text())


def read(name, key):
    return pd.read_csv(OUT / f"{name}.csv").set_index(key)


def pm(row, column, digits=1):
    return f"{row[column]:,.{digits}f} ± {row[column + '_std']:,.{digits}f}"


def architecture():
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8.5})
    fig, ax = plt.subplots(figsize=(3.4, 2.7), dpi=300)
    ax.set(xlim=(0, 10), ylim=(0, 8))
    ax.axis("off")
    boxes = {"osm": (2.4, 7.2, "OpenStreetMap\nroads (OSMnx)"),
             "sim": (7.6, 7.2, "Traffic simulator\n(synthetic trips)"),
             "graph": (2.4, 4.9, "Road graph\nnodes, edges"),
             "reg": (7.6, 4.9, "Regression model\n(degree 1, 2, 3)"),
             "search": (5, 2.6, "Search: BFS, DFS, UCS,\nA*, bidirectional UCS"),
             "app": (5, 0.6, "Streamlit map and comparison table")}
    for x, y, label in boxes.values():
        ax.text(x, y, label, ha="center", va="center",
                bbox=dict(boxstyle="square,pad=0.45", fc="white", ec="black", lw=0.9))
    arrows = [((2.4, 6.5), (2.4, 5.6), ""), ((7.6, 6.5), (7.6, 5.6), ""),
              ((2.4, 4.2), (4.0, 3.3), "topology "), ((7.6, 4.2), (6.0, 3.3), " predicted time"),
              ((5, 1.9), (5, 1.05), ""), ((4.3, 4.9), (5.35, 4.9), "")]
    for a, b, label in arrows:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9))
        if label:
            ax.text((a[0] + b[0]) / 2 + (-0.2 if a[0] < 5 else 0.2), (a[1] + b[1]) / 2 - 0.15,
                    label.strip(), ha="right" if a[0] < 5 else "left", va="center", style="italic")
    fig.savefig(OUT / "fig_architecture.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


REFERENCES = [
    'S. Russell and P. Norvig, |Artificial Intelligence: A Modern Approach|, 4th ed. Prentice Hall, 2020.',
    'H. Bast et al., "Route planning in transportation networks," in |Algorithm Engineering|, LNCS 9220. Springer, 2016, pp. 19–80.',
    'E. W. Dijkstra, "A note on two problems in connexion with graphs," |Numer. Math.|, vol. 1, no. 1, pp. 269–271, 1959.',
    'P. E. Hart, N. J. Nilsson, and B. Raphael, "A formal basis for the heuristic determination of minimum cost paths," |IEEE Trans. Syst. Sci. Cybern.|, vol. 4, no. 2, pp. 100–107, 1968.',
    'I. Pohl, "Heuristic search viewed as path finding in a graph," |Artif. Intell.|, vol. 1, no. 3–4, pp. 193–204, 1970.',
    'G. Boeing, "OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex street networks," |Comput. Environ. Urban Syst.|, vol. 65, pp. 126–139, 2017.',
    'OpenStreetMap contributors, "OpenStreetMap," 2026. [Online]. Available: https://www.openstreetmap.org',
    'A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems," |Technometrics|, vol. 12, no. 1, pp. 55–67, 1970.',
    'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," |J. Mach. Learn. Res.|, vol. 12, pp. 2825–2830, 2011.',
]

ALGORITHM = ["graph G, edge costs c > 0, start s, goal t, weight w ≥ 1",
             "path from s to t, or failure",
             ["g(s) ← 0; frontier ← {s} with priority w·h(s); closed ← ∅",
              "while frontier is not empty do",
              "    n ← remove the node with the lowest f from frontier",
              "    if n ∈ closed then continue",
              "    if n = t then return path by following parents from t",
              "    add n to closed",
              "    for each edge e = (n, m) with m ∉ closed do",
              "        if g(n) + c(e) < g(m) then    (g(m) = ∞ if m is new)",
              "            g(m) ← g(n) + c(e); parent(m) ← (n, e)",
              "            insert m with f(m) = g(m) + w·h(m)",
              "end while",
              "return failure"]]


def main(template, output):
    architecture()
    models, cv = read("models", "model"), read("model_selection", "degree")
    search, sweep = read("search", "method"), read("weighted_astar", "method")
    learn, heur = read("value_of_learning", "costs"), read("heuristic", "costs")
    rush = pd.read_csv(OUT / "rush_vs_night.csv").iloc[0]
    bands = read("error_by_length", "length")
    linear, chosen = models.loc["Linear"], models.loc[f"Polynomial ({info['chosen_degree']})"]
    A, U, B = search.loc["A* (w=1)"], search.loc["UCS"], search.loc["Bidirectional UCS"]

    doc = Document(template)
    p = Paper(doc)

    p.text(p.find("Specific, Informative"),
           "CampusNav: Comparing Search Algorithms on Learned Travel Times Around IoBM, Karachi")
    head = p.find("Artificial Intelligence Lab")
    p.text(head, "CSC 413 " + head.text.strip())

    abstract = p.find("Abstract")
    p.text(abstract, "Abstract—")
    run = abstract.add_run(
        "WRITE THIS LAST, 150–250 WORDS, IN YOUR OWN WORDS. Main numbers: "
        f"{info['nodes']:,} junctions; {info['pairs']} trips; polynomial RMSE {chosen.rmse:.2f} s "
        f"against {linear.rmse:.2f} s for linear; A* expands {100 * (1 - A.expanded / U.expanded):.0f}% "
        f"fewer nodes than UCS at the same cost; w = 2 costs {sweep.loc['w=2'].excess_pct:.2f}% extra time. "
        "Say that the travel times are simulated.")
    run.bold, run.font.size, run.font.highlight_color = True, Pt(9), 7
    index = p.find("Index Terms")
    p.text(index, "Index Terms—")
    run = index.add_run("A* search, heuristic search, polynomial regression, road networks, route planning, "
                        "uniform-cost search")
    run.bold, run.font.size = True, Pt(9)

    # I. Introduction
    p.note(p.find("Begin with the broad"), [
        "Context: route planning is a classic use of graph search [1], [2]. Local problem: getting to and from "
        "IoBM through Korangi at rush hour.",
        "Gap: textbook comparisons usually use distance as the cost. Here the cost is a learned travel time, which "
        "changes how useful the A* heuristic is.",
        "Questions: (Q1) How much work does A* save when costs are predicted times? (Q2) What does a heavier "
        "heuristic cost in route quality? (Q3) Do learned costs give better routes than distance?"])
    p.text(p.find("End the introduction"), "The contributions of this project are:")
    for start, value in (("an implementation of", "an implementation of BFS, DFS, UCS, weighted A* and "
                          "bidirectional UCS on a real road graph;"),
                         ("a comparison of", f"a comparison of them on {info['pairs']} trips using cost, nodes "
                          "expanded, runtime and memory;"),
                         ("a deployed web", "a web application that draws and compares the routes on a map.")):
        p.text(p.find(start), value)

    # II. Related work
    related = p.find("Group previous work")
    p.note(related, [
        "Read each source before citing it. Theme 1, exact search: Dijkstra [3] and A* [4]. Theme 2, trading "
        "optimality for speed: weighting the heuristic [5]. Theme 3, road networks: survey of fast methods with "
        "preprocessing [2]; OSMnx for street graphs [6] from OpenStreetMap [7]. Theme 4, regression: ridge [8], "
        "scikit-learn [9].",
        "End with how your work differs: learned time-of-day costs, no preprocessing, five algorithms on one "
        "Karachi network. Complete Table I from your reading."])
    table = p.following(p.find("TABLE I"), "tbl")
    for r, ref in ((1, "[4]"), (2, "[5]")):
        table.cell(r, 0).paragraphs[0].runs[0].text = ref

    # III. Methodology
    kinds = ", ".join(f"{v:,} {k}" for k, v in info["road_types"].items())
    p.note(p.find("State the dataset name"), [
        "Roads: OpenStreetMap [7], ODbL 1.0, downloaded with OSMnx [6] on 25 Dec 2026; drivable roads in a square "
        "reaching 3 km from IoBM in each direction; largest strongly connected part kept, so every trip has a "
        f"route. {info['nodes']:,} nodes, {info['edges']:,} directed edges ({kinds}).",
        f"Travel times: SYNTHETIC. {info['observations']:,} simulated trips over random edges and times. Speeds, "
        "morning and evening peaks and junction delays are our assumptions (src/traffic.py), with a hidden factor "
        "per road and 10% noise. Say this openly.",
        "Split: 70/30 by road, five seeds; both directions of a road stay on the same side, so no test road is "
        "seen in training."])
    p.note(p.find("Describe cleaning"), [
        "Road types: link roads merged with their main type. Hour: three sine/cosine pairs, so 23:59 is next to "
        "00:00 and two peaks can be fitted. Road type: one-hot. Then standardised. Nothing is missing. Give a "
        "reason for each step."])
    p.note(p.find("Formulate the problem"), [
        "States: junctions. Actions: drive along an outgoing edge. Step cost: predicted seconds for that edge at "
        "the departure hour. Goal: destination junction.",
        "Explain (1), then the heuristic in (2): d is haversine distance to the goal and v_max the highest "
        "straight-line speed over all edges at that hour. Prove it is admissible: no edge covers ground faster "
        "than v_max. It is also consistent, so nodes are never reopened. With weight w, cost ≤ w × optimal."])
    equation = p.find("f(n) = g(n)")
    second = p.after(equation, equation)
    for old in equation.runs:
        run = second.add_run("h(n) = w · d(n, t) / v_max" if "f(n)" in old.text else old.text.replace("1", "2"))
        run.font.name, run.italic = old.font.name, old.italic
    p.note(p.find("Present your main algorithm"), [
        "Introduce Algorithm 1. UCS is the same loop with h = 0. BFS and DFS replace the priority queue with a "
        "queue and a stack."])
    cell = p.following(second, "tbl").cell(0, 0)
    lines = cell.paragraphs
    lines[0].runs[-1].text = "Weighted A* graph search (w = 1 is A*)"
    lines[1].runs[-1].text = ALGORITHM[0]
    lines[2].runs[-1].text = ALGORITHM[1]
    for line in lines[4:]:
        p.drop(line)
    last = lines[3]
    for i, step in enumerate(ALGORITHM[2], 1):
        q = last if i == 1 else p.after(last, last)
        for r in list(q.runs):
            r._element.getparent().remove(r._element)
        q.add_run(f"{i}:  {step}").font.size = Pt(9)
        last = q

    design = p.note(p.find("Include a block diagram"), [
        "Walk through Fig. 1 from top to bottom, one sentence per box."])
    box = p.following(design, "tbl")
    if box is not None and "Insert figure" in box.cell(0, 0).text:
        p.drop(box)
    old = p.find("Fig. 1.")
    p.figure(old, OUT / "fig_architecture.png", "Fig. 1. CampusNav pipeline from map data to the web application.",
             "Block diagram: map and simulated trips feed the graph and regression, then search, then the app")
    p.drop(old)
    p.note(p.find("List the language"), [
        f"Python {info['python']}, scikit-learn {sklearn.__version__}, OSMnx 2.2.0, Streamlit 1.69.0. Processor: "
        f"{info['machine']}. Settings are in Table II; links are in Appendix A."])
    _table(p, "TABLE II", "II", "Hyperparameters and Settings", [
        ["Parameter", "Value", "How chosen"],
        ["Polynomial degree", info["chosen_degree"], "5-fold CV on training roads"],
        ["Ridge penalty", "1.0", "Fixed, for stability"],
        ["Speed cap", "80 km/h", "Safety bound"],
        ["Heuristic weights", "1, 1.5, 2, 3, 5", "Assignment + 2 extra"],
        ["Data seed", info["seed"], "Fixed"],
        ["Split and trip seeds", "0–4", "Fixed"]], [3.0, 2.4, 3.2])

    # IV. Experiments
    p.note(p.find("State your research questions"), [
        f"Restate Q1–Q3. Trips: 5 seeds × 40 random pairs at least 500 m apart = {info['pairs']}, weekday 08:30. "
        "Baselines: average speed for regression; BFS and DFS for search; distance-only costs for routing.",
        "Metrics: RMSE and R² for regression; path cost, nodes expanded, median runtime of 3 runs and peak "
        "tracemalloc memory for search. Say why nodes expanded is fairer than runtime. ± is the standard "
        "deviation over the 5 seeds."])
    results = p.find("Present main results")
    end = p.note(results, [
        f"Regression (Table III): polynomial degree 2 beats linear because time depends on products such as length "
        f"× road type. Cross-validation chose degree 2 ({cv.loc[2].cv_rmse:.2f} s) over 3 ({cv.loc[3].cv_rmse:.2f} "
        f"s). Error is concentrated in roads over 200 m (RMSE {bands.loc['>200 m'].poly2:.1f} s against "
        f"{bands.loc['<50 m'].poly2:.1f} s under 50 m)."])
    old_table = p.following(p.find("TABLE III"), "tbl")
    p.drop(old_table)
    p.drop(p.find("Main Results"))
    p.drop(p.find("TABLE III"))
    end = p.table(end, "III", "Travel-Time Regression on Unseen Roads (Mean ± Std, 5 Splits)",
                  [["Model", "RMSE (s)", "MAE (s)", "R²"]] +
                  [[n, pm(r, "rmse", 2), pm(r, "mae", 2), pm(r, "r2", 3)] for n, r in models.iterrows()],
                  [2.5, 2.1, 2.0, 2.1])
    end = _extra(p, end, results, [
        f"Search (Table IV, Fig. 2): UCS, A* and bidirectional UCS always return the same optimal cost. BFS is "
        f"{search.loc['BFS'].excess_pct:.1f}% slower and optimal on only {search.loc['BFS'].optimal_pct:.0f}% of "
        f"trips. DFS routes take {search.loc['DFS'].cost / U.cost:.0f} times as long. Point out honestly that A* "
        f"expands fewer nodes than UCS but is not faster here ({A.runtime_ms:.1f} against {U.runtime_ms:.1f} ms), "
        "because each new node needs a haversine calculation."])
    end = p.table(end, "IV", f"Search Algorithms on {info['pairs']} Trips (Mean ± Std, 5 Seeds)",
                  [["Method", "Cost (min)", "Expanded", "Time (ms)", "Mem. (KB)"]] +
                  [[n.replace("Bidirectional UCS", "Bidir. UCS"),
                    f"{r.cost / 60:.1f} ± {r.cost_std / 60:.1f}", pm(r, "expanded", 0),
                    pm(r, "runtime_ms"), pm(r, "memory_kb", 0)] for n, r in search.iterrows()],
                  [1.7, 2.0, 1.9, 1.6, 1.5])
    end = p.figure(end, OUT / "fig_expanded.png", "Fig. 2. Nodes expanded per search; bars are means and whiskers "
                   "are one standard deviation over 5 seeds.", "Bar chart of nodes expanded by five algorithms")
    w15, w2, w5 = (sweep.loc[f"w={w}"] for w in ("1.5", "2", "5"))
    end = _extra(p, end, results, [
        f"Weighted A* (Table V, Fig. 3): w = 1.5 and w = 2 expand {100 * (1 - w15.expanded / A.expanded):.0f}% and "
        f"{100 * (1 - w2.expanded / A.expanded):.0f}% fewer nodes than w = 1 for {w15.excess_pct:.2f}% and "
        f"{w2.excess_pct:.2f}% extra time. At w = 5 the extra time is {w5.excess_pct:.1f}%. The worst case never "
        "reaches the theoretical bound w."])
    end = p.table(end, "V", "Effect of the Heuristic Weight (Mean ± Std, 5 Seeds)",
                  [["w", "Expanded", "Extra time (%)", "Optimal (%)", "Worst ratio"]] +
                  [[n[2:], pm(r, "expanded", 0), pm(r, "excess_pct", 2), f"{r.optimal_pct:.0f}",
                    f"{r.worst_ratio:.2f}"] for n, r in sweep.iterrows()], [0.8, 2.1, 2.3, 1.7, 1.7])
    end = p.figure(end, OUT / "fig_weighted.png", "Fig. 3. Trade-off between search effort and route quality as "
                   "the heuristic weight grows.", "Line chart: expansions fall and extra time rises with w")
    end = _extra(p, end, results, [
        f"Are learned costs worth it? (Table VI) Routes planned on distance take {learn.loc['Distance only'].excess_pct:.1f}% "
        f"longer than the best route in the simulator, against {learn.loc['Polynomial (2)'].excess_pct:.1f}% with the "
        "degree 2 model.",
        f"Rush hour (Fig. 4): the same trips take {rush.slower_pct:.0f}% longer at 08:30 than at 03:00, and the best "
        f"route changes for {rush.route_changed_pct:.0f}% of trips."])
    end = p.table(end, "VI", "Routes Planned With Each Cost Model, Judged by the Simulator (08:30)",
                  [["Planned with", "Actual (min)", "Extra time (%)", "ETA error (%)"]] +
                  [[n, pm(r, "actual_min"), pm(r, "excess_pct"), pm(r, "eta_error_pct")]
                   for n, r in learn.iterrows()], [2.4, 2.1, 2.1, 2.1])
    end = p.figure(end, OUT / "fig_daily.png", "Fig. 4. Predicted weekday travel time for a 200 m segment by road "
                   "type.", "Line chart with morning and evening peaks for three road types")
    chart = p.following(end, "tbl")
    if chart is not None and "Insert chart" in chart.cell(0, 0).text:
        p.drop(chart)
    p.drop(next(q for q in doc.paragraphs if q.text.startswith("Fig. 2.") and "Describe" in q.text))

    # V, VI
    p.note(p.find("Interpret the results"), [
        f"Main insight: on distance, A* saves {heur.loc['distance'].saving_pct:.0f}% of expansions, but only "
        f"{heur.loc['predicted time'].saving_pct:.0f}% on predicted time. v_max is {info['max_speed_kmh']:.0f} km/h "
        f"while the network average is {info['mean_speed_kmh']:.0f} km/h, so h is only "
        f"{100 * heur.loc['predicted time'].h_over_true:.0f}% of the true cost (distance: "
        f"{100 * heur.loc['distance'].h_over_true:.0f}%). This also explains why w = 2 loses so little.",
        "Limitations: simulated travel times, so the regression recovers our own assumptions and real accuracy is "
        "unknown; one area; departure time fixed for the whole trip; OSM may miss turn bans; runtimes are for "
        "Python on one laptop. No personal data is used."])
    p.note(p.find("Restate the problem"), [
        "Answer Q1–Q3 in one sentence each with the key number. Next steps: record real trips with consent; "
        "landmark-based heuristics; a wheelchair-accessible route (OSM has almost no kerb or step data here)."])
    p.note(p.find("Optional. Thank"), ["Optional: thank the lab instructor and OpenStreetMap contributors."])

    # References
    items = [q for q in doc.paragraphs if q.text.strip().startswith(tuple(f"[{i}]" for i in range(1, 7)))]
    items = items[-6:]
    last = items[0]
    for q in items[1:]:
        p.drop(q)
    for i, ref in enumerate(REFERENCES, 1):
        q = last if i == 1 else p.after(last, last)
        for r in list(q.runs):
            r._element.getparent().remove(r._element)
        parts = [f"[{i}]\t" + ref.split("|")[0], *ref.split("|")[1:]]
        for j, part in enumerate(parts):
            run = q.add_run(part)
            run.font.size, run.italic = Pt(8), j == 1
        last = q
    p.note(p.find("List each AI tool"), [
        "The statement must be true. Facts to disclose: Claude (Anthropic) wrote the first version of the code, "
        "tests, experiment scripts, figures and tables in this repository, and the notes in this template. State "
        "what your team changed or rewrote, and how you checked it (for example: ran the tests, compared with "
        "NetworkX, re-ran the experiments, traced a search by hand)."])
    doc.save(output)
    print("saved", output)


def _extra(p, item, like, lines):
    """More highlighted notes in body style, after a table or figure."""
    q = p.after(item, like)
    return p.note(q, lines)


def _table(p, start, number, title, rows, widths):
    """Replace a template table and its two caption lines."""
    caption = p.find(start)
    old, title_line = p.following(caption, "tbl"), p.following(caption, "p")
    p.table(title_line, number, title, rows, widths)
    for item in (caption, title_line, old):
        p.drop(item)


if __name__ == "__main__":
    main(*sys.argv[1:3])
