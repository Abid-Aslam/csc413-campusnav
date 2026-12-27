from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    return AppTest.from_file(APP, default_timeout=60).run()


def test_opens_with_a_route(app):
    assert not app.exception
    assert app.metric[0].value.endswith("min")


def test_all_algorithms_and_optimal_ones_agree(app):
    app.pills(key="algorithms").set_value(["A*", "UCS", "BFS", "DFS", "Bidirectional UCS"]).run()
    assert not app.exception
    table = app.dataframe[0].value.set_index("Algorithm")["Travel time (min)"]
    assert table["A* (w=1)"] == table["UCS"] == table["Bidirectional UCS"] <= table["BFS"]


def test_same_place_twice_shows_a_warning(app):
    app.selectbox(key="goal").set_value(app.selectbox(key="start").value).run()
    assert not app.exception and app.warning


def test_no_algorithm_shows_a_hint(app):
    app.pills(key="algorithms").set_value([]).run()
    assert not app.exception and app.info


def test_explored_nodes_and_heavier_weight(app):
    app.selectbox(key="show").set_value("A*").run()
    app.slider(key="weight").set_value(2.0).run()
    assert not app.exception
    assert app.dataframe[0].value["Algorithm"][0] == "A* (w=2)"


def test_swap_exchanges_the_two_places(app):
    before = app.selectbox(key="start").value, app.selectbox(key="goal").value
    app.button[0].click().run()
    assert not app.exception
    assert (app.selectbox(key="goal").value, app.selectbox(key="start").value) == before
