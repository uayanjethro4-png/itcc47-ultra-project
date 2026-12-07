"""Seeded construction of connected geometry, without world entities."""
from random import Random

from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology


class TerrainGenerator:
    def __init__(self) -> None:
        pass

    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        if type(specification) is not TerrainGenerationSpec:
            raise TypeError("Expected TerrainGenerationSpec")
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        spec = specification
        random = Random(seed)
        cells = [(r, c) for r in range(spec.rows) for c in range(spec.columns)]
        board = set(cells)

        def adjacent(cell):
            r, c = cell
            return ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))

        def render(floor):
            return Terrain(tuple("".join("." if (r, c) in floor else "#"
                                         for c in range(spec.columns))
                                 for r in range(spec.rows)))

        for attempt in range(spec.max_attempts):
            count = spec.max_open_tiles
            if spec.topology is TerrainTopology.STRAIGHT_PATH:
                count = min(count, max(spec.rows, spec.columns))
                if count < max(2, spec.min_open_tiles):
                    break
                horizontal = spec.columns >= count
                if spec.rows >= count and horizontal:
                    horizontal = random.choice((True, False))
                if horizontal:
                    row = random.randrange(spec.rows)
                    first = random.randrange(spec.columns - count + 1)
                    floor = {(row, first + i) for i in range(count)}
                else:
                    column = random.randrange(spec.columns)
                    first = random.randrange(spec.rows - count + 1)
                    floor = {(first + i, column) for i in range(count)}
                return render(floor)

            if spec.topology is TerrainTopology.BENT_PATH:
                if spec.rows < 2 or spec.columns < 2 or count < 3:
                    break
                # Extend only the tip. A second old neighbor would make a
                # branch or cycle. Backtracking undoes unsuccessful choices.
                budget = 20000

                def extend(start, target):
                    nonlocal budget
                    path, floor = [start], {start}

                    def choices(cell):
                        candidates = [p for p in adjacent(cell)
                                      if p in board and p not in floor
                                      and sum(q in floor for q in adjacent(p)) == 1]
                        random.shuffle(candidates)
                        return candidates

                    # Each list remembers the unexplored choices at one tip.
                    # Using our own stack also supports paths longer than
                    # Python's recursion limit without changing that limit.
                    pending = [choices(start)]
                    while path and budget > 0:
                        budget -= 1
                        if len(path) == target:
                            if len({r for r, c in floor}) > 1 and len({c for r, c in floor}) > 1:
                                return floor
                            pending[-1].clear()
                        if not pending[-1]:
                            floor.remove(path.pop())
                            pending.pop()
                        else:
                            other = pending[-1].pop()
                            path.append(other)
                            floor.add(other)
                            pending.append(choices(other))
                    return None

                starts = cells.copy()
                random.shuffle(starts)
                for target in range(count, max(3, spec.min_open_tiles) - 1, -1):
                    for start in starts:
                        floor = extend(start, target)
                        if floor is not None:
                            return render(floor)
                        if budget <= 0:
                            break
                    if budget <= 0:
                        break
                continue

            if spec.topology is TerrainTopology.BRANCHING_TREE:
                # Full stripes separated by single connectors form a tree.
                # Trim leaves while retaining at least one branch.
                orientations = [False, True]
                random.shuffle(orientations)
                for transpose in orientations:
                    height, width = ((spec.columns, spec.rows) if transpose
                                     else (spec.rows, spec.columns))
                    floor = set()
                    for r in range(height):
                        columns = range(width) if r % 2 == 0 else [random.randrange(width)]
                        for c in columns:
                            floor.add((c, r) if transpose else (r, c))
                    while len(floor) > count:
                        leaves = [p for p in sorted(floor)
                                  if sum(q in floor for q in adjacent(p)) == 1]
                        random.shuffle(leaves)
                        removed = False
                        for leaf in leaves:
                            smaller = floor - {leaf}
                            if any(sum(q in smaller for q in adjacent(p)) >= 3 for p in smaller):
                                floor = smaller
                                removed = True
                                break
                        if not removed:
                            break
                    if (spec.min_open_tiles <= len(floor) <= count
                            and any(sum(q in floor for q in adjacent(p)) >= 3 for p in floor)):
                        return render(floor)
                continue

            # Adding boundary cells preserves connectivity.
            floor = {random.choice(cells)} if count else set()
            while len(floor) < count:
                boundary = sorted({q for p in floor for q in adjacent(p)
                                   if q in board and q not in floor})
                floor.add(random.choice(boundary))
            return render(floor)
        raise GenerationFailure("TerrainGenerator", "No terrain found within the attempt budget")
