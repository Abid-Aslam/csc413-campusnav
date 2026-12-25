"""BFS, DFS, UCS, (weighted) A* and bidirectional UCS, written from scratch.

Every function takes (graph, costs, start, goal), where costs[i] is the cost of
edge i, and returns a SearchResult. "Expanded" means the node was removed from
the frontier and its successors were generated.
"""
import heapq
from collections import deque
from dataclasses import dataclass, field
from itertools import count

from .graph import haversine


@dataclass
class SearchResult:
    found: bool
    path: list = field(default_factory=list)        # node ids
    path_edges: list = field(default_factory=list)  # edge ids
    cost: float = float("inf")
    expanded: int = 0
    max_frontier: int = 0
    order: list = field(default_factory=list)       # nodes in expansion order


def _finish(parent, start, goal, costs, order, max_frontier):
    """Follow parent links back from the goal. parent[v] = (u, edge id)."""
    nodes, edges = [goal], []
    while nodes[-1] != start:
        previous, edge = parent[nodes[-1]]
        nodes.append(previous)
        edges.append(edge)
    nodes.reverse()
    edges.reverse()
    return SearchResult(True, nodes, edges, sum(costs[i] for i in edges),
                        len(order), max_frontier, order)


def _failure(order, max_frontier):
    return SearchResult(False, expanded=len(order), max_frontier=max_frontier,
                        order=order)


def bfs(graph, costs, start, goal):
    """FIFO frontier: fewest edges, ignores cost."""
    frontier, parent = deque([start]), {start: None}
    order, biggest = [], 1
    while frontier:
        node = frontier.popleft()
        if node == goal:
            return _finish(parent, start, goal, costs, order, biggest)
        order.append(node)
        for nxt, edge in graph.out[node]:
            if nxt not in parent:
                parent[nxt] = (node, edge)
                frontier.append(nxt)
        biggest = max(biggest, len(frontier))
    return _failure(order, biggest)


def dfs(graph, costs, start, goal):
    """LIFO frontier with an explored set: complete here, but not optimal."""
    stack, parent, explored = [(start, None)], {}, set()
    order, biggest = [], 1
    while stack:
        node, link = stack.pop()
        if node in explored:
            continue
        explored.add(node)
        parent[node] = link
        if node == goal:
            return _finish(parent, start, goal, costs, order, biggest)
        order.append(node)
        for nxt, edge in reversed(graph.out[node]):
            if nxt not in explored:
                stack.append((nxt, (node, edge)))
        biggest = max(biggest, len(stack))
    return _failure(order, biggest)


def _best_first(graph, costs, start, goal, h):
    """Expand the node with the lowest f(n) = g(n) + h(n)."""
    g, parent, closed = {start: 0.0}, {start: None}, set()
    tie = count()  # equal f values leave the queue in insertion order
    frontier = [(h(start), next(tie), start)]
    order, biggest = [], 1
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node in closed:      # an outdated, more expensive entry
            continue
        if node == goal:        # tested on removal, which optimality needs
            return _finish(parent, start, goal, costs, order, biggest)
        closed.add(node)
        order.append(node)
        for nxt, edge in graph.out[node]:
            new_g = g[node] + costs[edge]
            if nxt not in closed and new_g < g.get(nxt, float("inf")):
                g[nxt] = new_g
                parent[nxt] = (node, edge)
                heapq.heappush(frontier, (new_g + h(nxt), next(tie), nxt))
        biggest = max(biggest, len(frontier))
    return _failure(order, biggest)


def ucs(graph, costs, start, goal):
    """Best-first search with h = 0: optimal for positive costs."""
    return _best_first(graph, costs, start, goal, lambda n: 0.0)


def astar(graph, costs, start, goal, weight=1.0, max_speed=None):
    """A* with h(n) = weight * haversine(n, goal) / max_speed.

    weight = 1 is optimal. For weight > 1 the cost is at most weight * optimal.
    Pass max_speed when running many searches on the same costs.
    """
    speed = max_speed or graph.max_speed(costs)
    target, coords = graph.coords[goal], graph.coords
    return _best_first(graph, costs, start, goal,
                       lambda n: weight * haversine(coords[n], target) / speed)


def bidirectional_ucs(graph, costs, start, goal):
    """UCS from both ends; stops when no unseen meeting point can be cheaper."""
    if start == goal:
        return SearchResult(True, [start], [], 0.0)
    links = (graph.out, graph.into)
    g = ({start: 0.0}, {goal: 0.0})
    parent = ({start: None}, {goal: None})
    closed = (set(), set())
    heaps = ([(0.0, start)], [(0.0, goal)])
    best, meeting, order, biggest = float("inf"), None, [], 2
    while heaps[0] and heaps[1]:
        if heaps[0][0][0] + heaps[1][0][0] >= best:
            break
        side = 0 if heaps[0][0][0] <= heaps[1][0][0] else 1
        dist, node = heapq.heappop(heaps[side])
        if node in closed[side]:
            continue
        closed[side].add(node)
        order.append(node)
        for nxt, edge in links[side][node]:
            new_g = dist + costs[edge]
            if new_g < g[side].get(nxt, float("inf")):
                g[side][nxt] = new_g
                parent[side][nxt] = (node, edge)
                heapq.heappush(heaps[side], (new_g, nxt))
                total = new_g + g[1 - side].get(nxt, float("inf"))
                if total < best:
                    best, meeting = total, nxt
        biggest = max(biggest, len(heaps[0]) + len(heaps[1]))
    if meeting is None:
        return _failure(order, biggest)
    result = _finish(parent[0], start, meeting, costs, order, biggest)
    node = meeting
    while node != goal:         # append the half found from the goal
        node, edge = parent[1][node]
        result.path.append(node)
        result.path_edges.append(edge)
    result.cost = sum(costs[i] for i in result.path_edges)
    return result


ALGORITHMS = {
    "BFS": bfs,
    "DFS": dfs,
    "UCS": ucs,
    "A*": astar,
    "Bidirectional UCS": bidirectional_ucs,
}
