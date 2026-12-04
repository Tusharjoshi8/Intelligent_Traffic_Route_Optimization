import math

from evaluation.osm_cvrp_algorithm_comparison import _shortest_paths


def test_shortest_paths_respect_directed_road_links():
    graph = {
        "depot": {"east": 2.0},
        "east": {"north": 3.0},
        "north": {},
    }

    distances = _shortest_paths(graph, "depot")
    reverse_distances = _shortest_paths(graph, "east")

    assert math.isclose(distances["north"], 5.0)
    assert "depot" not in reverse_distances
