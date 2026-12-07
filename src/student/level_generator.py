"""Assemble a level, checking the original request before returning it."""
from random import Random

from src.api import (GenerationFailure, LevelDefinition, LevelSpecification,
                     TerrainGeneratorContract, TerrainTopology,
                     to_artifact_definition, to_character_definition, to_enemy_definition)
from src.student.artifact import Artifact
from src.student.character import Character
from src.student.enemy import Enemy
from src.student.geometry import alternate_path, distances, floor_graph


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        if type(specification) is not LevelSpecification:
            raise TypeError("Expected LevelSpecification")
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        spec = specification
        random = Random(seed)
        for attempt in range(spec.max_attempts):
            try:
                terrain = self._terrain_generator.generate_terrain(spec.terrain_spec, seed + attempt)
            except GenerationFailure:
                continue
            graph = floor_graph(terrain)
            if len(graph) < 2:
                continue
            if len(distances(graph, next(iter(graph)))) != len(graph):
                continue
            if sum(len(edges) >= 3 for edges in graph.values()) < spec.min_branch_tiles:
                continue
            if sum(len(edges) == 1 for edges in graph.values()) > spec.max_dead_end_tiles:
                continue
            endpoints = list(graph)
            if spec.terrain_spec.topology in (TerrainTopology.STRAIGHT_PATH,
                                               TerrainTopology.BENT_PATH,
                                               TerrainTopology.BRANCHING_TREE):
                endpoints = [p for p in endpoints if len(graph[p]) == 1]
            random.shuffle(endpoints)
            pair = None
            for start in endpoints:
                lengths = distances(graph, start)
                for end in endpoints:
                    if start == end:
                        continue
                    moves = lengths[end]
                    if not spec.min_route_moves <= moves <= spec.max_route_moves:
                        continue
                    if moves + 1 > spec.max_turns:
                        continue
                    if spec.require_alternate_path and not alternate_path(graph, start, end):
                        continue
                    pair = start, end
                    break
                if pair is not None:
                    break
            if pair is None:
                continue
            start, end = pair
            available = [p for p in graph if spec.allow_entities_on_endpoints or p not in pair]
            # Enemies cannot start on the explorer even when endpoint placement
            # is allowed. Place them first so artifacts cannot use their slots.
            enemy_slots = [p for p in available if p != start]
            total = spec.artifact_count + spec.enemy_count
            if ((spec.enemy_count and not enemy_slots) or (total and not available)
                    or (not spec.allow_entity_overlap and total > len(available))):
                continue
            random.shuffle(enemy_slots)
            enemies = []
            for index in range(spec.enemy_count):
                if not enemy_slots:
                    break
                position = random.choice(enemy_slots) if spec.allow_entity_overlap else enemy_slots.pop()
                penalty = random.randint(spec.enemy_penalty_min, spec.enemy_penalty_max)
                enemies.append(to_enemy_definition(Enemy(f"enemy-{index}", position, penalty)))
                if not spec.allow_entity_overlap:
                    available.remove(position)
            if len(enemies) != spec.enemy_count:
                continue
            artifacts = []
            for index in range(spec.artifact_count):
                position = random.choice(available)
                if not spec.allow_entity_overlap:
                    available.remove(position)
                value = random.randint(spec.artifact_value_min, spec.artifact_value_max)
                artifacts.append(to_artifact_definition(Artifact(f"artifact-{index}", position, value)))
            # A conservative completion allowance includes every static enemy.
            # It guarantees enough actions without claiming an optimal route.
            if distances(graph, start)[end] + len(enemies) + 1 > spec.max_turns:
                continue
            return LevelDefinition(level_id=spec.level_id, profile_id=spec.profile_id, seed=seed,
                terrain=terrain, start=start, exit=end,
                character=to_character_definition(Character(spec.agent_id)),
                artifacts=tuple(artifacts), enemies=tuple(enemies))
        raise GenerationFailure("LevelGenerator", "No level found within the attempt budget")
