"""Plan legal actions from the current observation, including optional rewards."""
from collections import deque
from heapq import heappop, heappush
from itertools import count

from src.api import WorldAction, WorldActionType, WorldSnapshot
from src.student.geometry import floor_graph


MOVES = {(-1, 0): WorldActionType.MOVE_NORTH, (1, 0): WorldActionType.MOVE_SOUTH,
         (0, -1): WorldActionType.MOVE_WEST, (0, 1): WorldActionType.MOVE_EAST}


class AgentController:
    """A new controller is constructed for each run; arrival still needs EXIT."""

    def __init__(self) -> None:
        pass

    def choose_action(self, state: WorldSnapshot, agent_id: str) -> WorldAction:
        if agent_id != state.agent_id:
            raise ValueError("The controller was asked to control a different agent")
        if (state.agent_position == state.exit_position
                and WorldActionType.EXIT in state.allowed_actions
                and all(a.artifact_id in state.collected_artifact_ids for a in state.level.artifacts)):
            return WorldAction(WorldActionType.EXIT)
        if (not state.level.patrols
                and all(a.artifact_id in state.collected_artifact_ids for a in state.level.artifacts)
                and all(e.enemy_id in state.defeated_enemy_ids for e in state.level.enemies)):
            return self._walk_to_exit(state)
        action = self._plan(state)
        if action is None and not state.level.patrols:
            # Under a tight cap, a faster route with an expensive encounter can
            # succeed where the cheapest route takes too many actions.
            action = self._plan(state, fastest=True)
        if action is None:
            raise ValueError("No safe exit route within the current action limits")
        return action

    def _walk_to_exit(self, state):
        """With no remaining objects, ordinary BFS finds the shortest walk."""
        graph = floor_graph(state.terrain)
        pending = deque([(state.agent_position, None, 0)])
        visited = {state.agent_position}
        remaining = min(state.max_turns, state.deadline_turn or state.max_turns) - state.turn
        while pending:
            position, first, moves = pending.popleft()
            if position == state.exit_position:
                if WorldActionType.EXIT in state.allowed_actions and moves + 1 <= remaining:
                    return first
                break
            for other in graph[position]:
                kind = MOVES[(other.row - position.row, other.column - position.column)]
                if other not in visited and kind in state.allowed_actions:
                    visited.add(other)
                    pending.append((other, first or WorldAction(kind), moves + 1))
        raise ValueError("No exit route within the current action limits")

    def _patrol_positions(self, state, elapsed):
        """Use observed phases, then advance once per planned non-EXIT action."""
        observations = {e.enemy_id: e for e in state.enemy_observations}
        positions = set()
        for patrol in state.level.patrols:
            observation = observations.get(patrol.enemy_id)
            phase = (observation.phase if observation is not None and observation.phase is not None
                     else (patrol.initial_phase + state.turn) % patrol.period)
            positions.add(patrol.positions[(phase + elapsed) % patrol.period])
        return positions

    def _plan(self, state, fastest=False):
        """Dijkstra search: each node records location and completed interactions.

        Static states keep their cheapest cost. Patrol states also keep elapsed
        turns because the same tile can be safe now and dangerous next turn.
        Only the first action is retained; the next snapshot triggers replanning.
        """
        graph = floor_graph(state.terrain)
        allowed = set(state.allowed_actions)
        patrol_ids = {p.enemy_id for p in state.level.patrols}
        artifacts = state.level.artifacts
        enemies = [e for e in state.level.enemies if e.enemy_id not in patrol_ids]
        observations = {e.enemy_id: e.position for e in state.enemy_observations}
        enemy_positions = {e.enemy_id: observations.get(e.enemy_id, e.position) for e in enemies}
        collected = frozenset(state.collected_artifact_ids)
        defeated = frozenset(state.defeated_enemy_ids)
        remaining = min(state.max_turns, state.deadline_turn or state.max_turns) - state.turn
        current_cost = state.turn + sum(e.encounter_penalty for e in enemies if e.enemy_id in defeated)
        timed = bool(state.level.patrols)
        serial = count()

        def key(position, collected, defeated, elapsed):
            return (position, collected, defeated, elapsed if timed else 0)

        initial = key(state.agent_position, collected, defeated, 0)
        # Heap entries carry priority, tie-breaker, actual cost, elapsed actions,
        # position, collected IDs, defeated IDs, and first action.
        pending = [(0, next(serial), 0, 0, state.agent_position, collected, defeated, None)]
        best = {initial: (0, 0)}
        chosen = None
        best_finish = None
        while pending:
            priority, _, cost, elapsed, position, collected, defeated, first = heappop(pending)
            node = key(position, collected, defeated, elapsed)
            if best.get(node) != (priority, elapsed):
                continue
            if position == state.exit_position and WorldActionType.EXIT in allowed and elapsed + 1 <= remaining:
                total_cost = current_cost + cost + 1
                excess = max(0, total_cost - state.baseline_cost)
                reward = sum(a.value for a in artifacts if a.artifact_id in collected)
                points = (max(0, state.base_points + reward - state.deduction_rate * excess)
                          if excess < state.zero_score_excess else 0)
                finish = (points, -total_cost, -elapsed)
                if best_finish is None or finish > best_finish:
                    best_finish = finish
                    chosen = first or WorldAction(WorldActionType.EXIT)
                # Continue exploring past the exit in case an uncollected artifact yields more points.
            if elapsed + 1 >= remaining:
                continue
            occupied = self._patrol_positions(state, elapsed) if timed else set()
            next_patrol = self._patrol_positions(state, elapsed + 1) if timed else set()
            occupied.update(enemy_positions[e.enemy_id] for e in enemies
                            if e.enemy_id not in defeated and enemy_positions[e.enemy_id] is not None)
            options = []
            for other in graph[position]:
                direction = (other.row - position.row, other.column - position.column)
                kind = MOVES[direction]
                if kind in allowed and other not in occupied:
                    options.append((other, collected, defeated, 0, WorldAction(kind)))
            if WorldActionType.COLLECT in allowed:
                for artifact in artifacts:
                    if artifact.position == position and artifact.artifact_id not in collected:
                        options.append((position, collected | {artifact.artifact_id}, defeated, 0,
                                        WorldAction(WorldActionType.COLLECT, target_id=artifact.artifact_id)))
            if WorldActionType.ENGAGE in allowed:
                for enemy in enemies:
                    enemy_position = enemy_positions[enemy.enemy_id]
                    if (enemy.enemy_id not in defeated and enemy_position is not None
                            and position.manhattan_distance(enemy_position) == 1):
                        options.append((position, collected, defeated | {enemy.enemy_id}, enemy.encounter_penalty,
                                        WorldAction(WorldActionType.ENGAGE, target_id=enemy.enemy_id)))
            if timed and WorldActionType.WAIT in allowed:
                options.append((position, collected, defeated, 0, WorldAction.wait()))
            for other, new_collected, new_defeated, penalty, action in options:
                # Occupancy at action start prevents entering a departing patrol;
                # next occupancy prevents moving or waiting into its next step.
                if other in next_patrol:
                    continue
                new_elapsed = elapsed + 1
                new_cost = cost + 1 + penalty
                new_priority = new_elapsed if fastest else new_cost
                next_node = key(other, new_collected, new_defeated, new_elapsed)
                label = (new_priority, new_elapsed)
                if next_node not in best or label < best[next_node]:
                    best[next_node] = label
                    heappush(pending, (new_priority, next(serial), new_cost, new_elapsed,
                                      other, new_collected, new_defeated, first or action))
        return chosen
