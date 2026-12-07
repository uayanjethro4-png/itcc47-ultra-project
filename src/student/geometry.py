"""Small shared floor-graph operations for generation and navigation."""
from collections import deque

from src.api import Position


def neighbors(position):
    row, column = position.row, position.column
    return (Position(row - 1, column), Position(row + 1, column),
            Position(row, column - 1), Position(row, column + 1))


def floor_graph(terrain):
    floor = {Position(row, column)
             for row, symbols in enumerate(terrain.terrain_rows)
             for column, symbol in enumerate(symbols) if symbol == "."}
    return {cell: tuple(other for other in neighbors(cell) if other in floor)
            for cell in sorted(floor)}


def distances(graph, start, blocked_edge=None):
    """BFS visits each reachable floor cell once, in increasing distance."""
    result = {start: 0}
    pending = deque([start])
    while pending:
        cell = pending.popleft()
        for other in graph[cell]:
            if blocked_edge is not None and {cell, other} == set(blocked_edge):
                continue
            if other not in result:
                result[other] = result[cell] + 1
                pending.append(other)
    return result


def alternate_path(graph, start, end):
    """Removing an edge of one endpoint path tests for a different path."""
    lengths = distances(graph, start)
    cell = end
    while cell != start:
        previous = next(other for other in graph[cell]
                        if lengths[other] == lengths[cell] - 1)
        if end in distances(graph, start, (previous, cell)):
            return True
        cell = previous
    return False
