from abc import ABC, abstractmethod, abstractproperty
from copy import deepcopy
from typing import Any, Dict
from itertools import combinations_with_replacement
from random import choice, shuffle
from math import inf
from numpy.random import default_rng
import numpy as np


class Distribution(ABC):
    @abstractmethod
    def generate(self) -> Dict[str, Any]:
        pass
        # metoda care genereaza si returneaza continutul

    @property
    @abstractproperty
    def n_tasks(self) -> int:
        pass
        # nr variantelor posibile de continut


DISTRIBUTION_MAP = {}
# dictionar in care asociez numele generatorului cu clasa Python coresp

def get_distribution(key):
    return DISTRIBUTION_MAP[key]


def register_distribution(key, cls):
    DISTRIBUTION_MAP[key] = cls


class FixedDistribution(Distribution):

    # primeste o lista de variante definite si selecteaza una din ele
    # la antrenare - le selecteaza aleatoriu
    # la testare - parcurge variantele in ordine

    """A generic disribution that draws from a fixed list.
    May operate in test mode, where items are drawn sequentially,
    or train mode where items are drawn randomly. Example uses of this
    are for team generation or per-agent accuracy generation in SMAC by
    drawing from separate fixed lists at test and train time.
    """

    def __init__(self, config):
        """
        Args:
            config (dict): Must contain `env_key`, `test_mode` and `items`
            entries. `env_key` is the key to pass to the environment so that it
            recognises what to do with the list. `test_mode` controls the sampling
            behaviour (sequential if true, uniform at random if false), `items`
            is the list of items (team configurations/accuracies etc.) to sample from.
        """
        self.config = config
        self.env_key = config["env_key"]
        self.test_mode = config["test_mode"]
        self.teams = config["items"]
        self.index = 0

    def generate(self) -> Dict[str, Dict[str, Any]]:
        """Returns:
        Dict: Returns a dict of the form
        {self.env_key: {"item": <item>, "id": <item_index>}}
        """
        if self.test_mode:
            team = self.teams[self.index]
            team_id = self.index
            self.index = (self.index + 1) % len(self.teams)
            shuffle(team)
            return {self.env_key: {"item": team, "id": team_id}}
        else:
            team = choice(self.teams)
            team_id = self.teams.index(team)
            shuffle(team)
            return {self.env_key: {"item": team, "id": team_id}}

    @property
    def n_tasks(self):
        return len(self.teams)


register_distribution("fixed", FixedDistribution)


class AllTeamsDistribution(Distribution):

    # calc combinatiile posibile de unitati care pot alcatui o echipa,
    # apoi selecteaza aleatoriu una din combinatii

    def __init__(self, config):
        self.config = config
        self.units = config["unit_types"]
        self.n_units = config["n_units"]
        self.exceptions = config.get("exception_unit_types", [])
        self.env_key = config["env_key"]
        self.combinations = list(
            combinations_with_replacement(self.units, self.n_units)
        )

    def generate(self) -> Dict[str, Dict[str, Any]]:
        team = []
        while not team or all(member in self.exceptions for member in team):
            team = list(choice(self.combinations))
            team_id = self.combinations.index(tuple(team))
            shuffle(team)
        return {
            self.env_key: {
                "ally_team": team,
                "enemy_team": team,
                "id": team_id,
            }
        }

    @property
    def n_tasks(self):
        # TODO adjust so that this can handle exceptions
        assert not self.exceptions
        return len(self.combinations)


register_distribution("all_teams", AllTeamsDistribution)


class WeightedTeamsDistribution(Distribution):

    # clasa genereaza componenta echipelor folosind probabilitati

    def __init__(self, config):
        self.config = config
        self.units = np.array(config["unit_types"])
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        # assert (
        #     self.n_enemies >= self.n_units
        # ), "Only handle larger number of enemies than allies"
        self.weights = np.array(config["weights"])
        # unit types that cannot make up the whole team
        self.exceptions = config.get("exception_unit_types", set())
        self.rng = default_rng()
        self.env_key = config["env_key"]

    def _gen_team(self, n_units: int, use_exceptions: bool):
        team = []
        while not team or (
            all(member in self.exceptions for member in team)
            and use_exceptions
        ):
            team = list(
                self.rng.choice(self.units, size=(n_units,), p=self.weights)
            )
            shuffle(team)
        return team

    def generate(self) -> Dict[str, Dict[str, Any]]:
        team = self._gen_team(self.n_units, use_exceptions=True)
        enemy_team = team.copy()
        if self.n_enemies > self.n_units:
            extra_enemies = self._gen_team(
                self.n_enemies - self.n_units, use_exceptions=True
            )
            enemy_team.extend(extra_enemies)
        elif self.n_enemies < self.n_units:
            enemy_team = enemy_team[:self.n_enemies]

        return {
            self.env_key: {
                "ally_team": team,
                "enemy_team": enemy_team,
                "id": 0,
            }
        }

    @property
    def n_tasks(self):
        return inf


register_distribution("weighted_teams", WeightedTeamsDistribution)


class PerAgentUniformDistribution(Distribution):

    # generator generic de valori aleatorii intr un interval

    """A generic distribution for generating some information per-agent drawn
    from a uniform distribution in a specified range.
    """

    def __init__(self, config):
        self.config = config
        self.lower_bound = config["lower_bound"]
        self.upper_bound = config["upper_bound"]
        self.env_key = config["env_key"]
        self.n_units = config["n_units"]
        self.rng = default_rng()

    def generate(self) -> Dict[str, Dict[str, Any]]:
        probs = self.rng.uniform(
            low=self.lower_bound,
            high=self.upper_bound,
            size=(self.n_units, len(self.lower_bound)),
        )
        return {self.env_key: {"item": probs, "id": 0}}

    @property
    def n_tasks(self):
        return inf


register_distribution("per_agent_uniform", PerAgentUniformDistribution)


class MaskDistribution(Distribution):
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.mask_probability = config["mask_probability"]
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        self.rng = default_rng()

    def generate(self) -> Dict[str, Dict[str, Any]]:
        mask = self.rng.choice(
            [0, 1],
            size=(self.n_units, self.n_enemies),
            p=[
                self.mask_probability,
                1.0 - self.mask_probability,
            ],
        )
        return {"enemy_mask": {"item": mask, "id": 0}}

    @property
    def n_tasks(self):
        return inf


register_distribution("mask", MaskDistribution)


class ReflectPositionDistribution(Distribution):

    # generatorul care plaseaza aliatii si inamicii in pozitii simetrice

    """Distribution that will generate enemy and ally
    positions. Generates ally positions uniformly at
    random and then reflects these in a vertical line
    half-way across the map to get the enemy positions.
    Only works when the number of agents and enemies is the same.
    """

    def __init__(self, config):
        self.config = config
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        # assert (
        #     self.n_enemies >= self.n_units
        # ), "Number of enemies must be >= number of units"
        self.map_x = config["map_x"]
        self.map_y = config["map_y"]
        config_copy = deepcopy(config)
        config_copy["env_key"] = "ally_start_positions"
        config_copy["lower_bound"] = (0, 0)
        # subtract one from the x coordinate because SC2 goes wrong
        # when you spawn ally and enemy units on top of one another
        # -1 gives a sensible 'buffer zone' of size 2
        config_copy["upper_bound"] = (self.map_x / 2 - 1, self.map_y)
        self.pos_generator = PerAgentUniformDistribution(config_copy)
        if self.n_enemies > self.n_units:
            enemy_config_copy = deepcopy(config)
            enemy_config_copy["env_key"] = "enemy_start_positions"
            enemy_config_copy["lower_bound"] = (self.map_x / 2, 0)
            enemy_config_copy["upper_bound"] = (self.map_x, self.map_y)
            enemy_config_copy["n_units"] = self.n_enemies - self.n_units
            self.enemy_pos_generator = PerAgentUniformDistribution(
                enemy_config_copy
            )

    def generate(self) -> Dict[str, Dict[str, Any]]:
        ally_positions_dict = self.pos_generator.generate()
        ally_positions = ally_positions_dict["ally_start_positions"]["item"]
        enemy_positions = np.zeros((self.n_enemies, 2))
        if self.n_enemies >= self.n_units:
            enemy_positions[: self.n_units, 0] = self.map_x - ally_positions[:, 0]
            enemy_positions[: self.n_units, 1] = ally_positions[:, 1]
            if self.n_enemies > self.n_units:
                gen_enemy_positions = self.enemy_pos_generator.generate()
                gen_enemy_positions = gen_enemy_positions["enemy_start_positions"][
                    "item"
                ]
                enemy_positions[self.n_units:, :] = gen_enemy_positions
        else:
            enemy_positions[:, 0] = self.map_x - ally_positions[: self.n_enemies, 0]
            enemy_positions[:, 1] = ally_positions[: self.n_enemies, 1]
        return {
            "ally_start_positions": {"item": ally_positions, "id": 0},
            "enemy_start_positions": {"item": enemy_positions, "id": 0},
        }

    @property
    def n_tasks(self) -> int:
        return inf


register_distribution("reflect_position", ReflectPositionDistribution)


class SurroundedPositionDistribution(Distribution):

    # genereaza un scenariu in care aliatii pornesc din centrul hartii,
    # iar inamicii sunt distribuiti in grupuri pe directii diagonale

    """Distribution that generates ally positions in a
    circle at the centre of the map, and then has enemies
    randomly distributed in the four diagonal directions at a
    random distance.
    """

    def __init__(self, config):
        self.config = config
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        self.map_x = config["map_x"]
        self.map_y = config["map_y"]
        self.rng = default_rng()

    def generate(self) -> Dict[str, Dict[str, Any]]:
        # need multiple centre points because SC2 does not cope with
        # spawning ally and enemy units on top of one another in some
        # cases
        offset = 2
        centre_point = np.array([self.map_x / 2, self.map_y / 2])
        diagonal_to_centre_point = {
            0: np.array([self.map_x / 2 - offset, self.map_y / 2 - offset]),
            1: np.array([self.map_x / 2 - offset, self.map_y / 2 + offset]),
            2: np.array([self.map_x / 2 + offset, self.map_y / 2 + offset]),
            3: np.array([self.map_x / 2 + offset, self.map_y / 2 - offset]),
        }
        ally_position = np.tile(centre_point, (self.n_units, 1))
        enemy_position = np.zeros((self.n_enemies, 2))
        # decide on the number of groups (between 1 and 4)
        n_groups = self.rng.integers(1, 5)
        # generate the number of enemies in each group
        group_membership = self.rng.multinomial(
            self.n_enemies, np.ones(n_groups) / n_groups
        )
        # decide on the distance along the diagonal for each group
        group_position = self.rng.uniform(size=(n_groups,))
        group_diagonals = self.rng.choice(
            np.array(range(4)), size=(n_groups,), replace=False
        )

        diagonal_to_point_map = {
            0: np.array([0, 0]),
            1: np.array([0, self.map_y]),
            2: np.array([self.map_x, self.map_y]),
            3: np.array([self.map_x, 0]),
        }
        unit_index = 0
        for i in range(n_groups):
            t = group_position[i]
            enemy_position[
                unit_index : unit_index + group_membership[i], :
            ] = diagonal_to_centre_point[
                group_diagonals[i]
            ] * t + diagonal_to_point_map[
                group_diagonals[i]
            ] * (
                1 - t
            )
            unit_index += group_membership[i]

        return {
            "ally_start_positions": {"item": ally_position, "id": 0},
            "enemy_start_positions": {"item": enemy_position, "id": 0},
        }

    @property
    def n_tasks(self):
        return inf


register_distribution("surrounded", SurroundedPositionDistribution)

# If this becomes common, then should work on a more satisfying way
# of doing this
class SurroundedAndReflectPositionDistribution(Distribution):
    def __init__(self, config):
        self.p_threshold = config["p"]
        self.surrounded_distribution = SurroundedPositionDistribution(config)
        self.reflect_distribution = ReflectPositionDistribution(config)
        self.rng = default_rng()

    def generate(self) -> Dict[str, Dict[str, Any]]:
        p = self.rng.random()
        if p > self.p_threshold:
            return self.surrounded_distribution.generate()
        else:
            return self.reflect_distribution.generate()

    @property
    def n_tasks(self):
        return inf


register_distribution(
    "surrounded_and_reflect", SurroundedAndReflectPositionDistribution
)

class AlliesSurroundEnemiesDistribution(Distribution):
    def __init__(self, config):
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        self.map_x = config["map_x"]
        self.map_y = config["map_y"]

        self.enemy_radius = config.get("enemy_radius", 3)
        self.min_ally_radius = config.get("min_ally_radius", 7)
        self.max_ally_radius = config.get("max_ally_radius", 12)
        self.min_distance = config.get("min_distance", 1.5)

        self.center = np.array([self.map_x / 2, self.map_y / 2])
        self.rng = default_rng(config.get("seed"))

        if self.n_units < 1 or self.n_enemies < 1:
            raise ValueError("Both teams must have at least one unit")

        if self.enemy_radius <= 0 or self.min_distance <= 0:
            raise ValueError("Radius and minimum distance must be positive")

        if not self.enemy_radius + self.min_distance <= self.min_ally_radius <= self.max_ally_radius <= min(self.map_x, self.map_y) / 2 - 1:
            raise ValueError("Invalid radii for the map size")

    def _generate_positions(self, count, radius, on_circle):
        positions = []

        for _ in range(count):
            for _ in range(1000):
                angle = self.rng.uniform(0, 2 * np.pi)

                distance = radius if on_circle else radius * np.sqrt(self.rng.random())

                position = self.center + distance * np.array([np.cos(angle), np.sin(angle)])

                if all(np.linalg.norm(position - other) >= self.min_distance for other in positions):
                    positions.append(position)
                    break
            else:
                raise RuntimeError("Could not generate positions without overlap")

        return np.array(positions)

    def generate(self) -> Dict[str, Dict[str, Any]]:
        ally_radius = self.rng.uniform(self.min_ally_radius, self.max_ally_radius)

        ally_positions = self._generate_positions(self.n_units, ally_radius, True)
        enemy_positions = self._generate_positions(self.n_enemies, self.enemy_radius, False)

        return {
            "ally_start_positions": {"item": ally_positions, "id": 0},
            "enemy_start_positions": {"item": enemy_positions, "id": 0},
        }
    
    @property
    def n_tasks(self):
        return inf


register_distribution("allies_surround_enemies", AlliesSurroundEnemiesDistribution)

class EnemiesAmbushAlliesDistribution(Distribution):
    def __init__(self, config):
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        self.map_x = config["map_x"]
        self.map_y = config["map_y"]

        self.edge_depth = config.get("edge_depth", 5)
        self.forward_offset = config.get("forward_offset", 7)
        self.side_offset = config.get("side_offset", 8)
        self.cluster_radius = config.get("cluster_radius", 3)
        self.min_distance = config.get("min_distance", 1.5)

        self.center = np.array([self.map_x / 2, self.map_y / 2])
        self.rng = default_rng(config.get("seed"))

        if self.n_units < 1 or self.n_enemies < 2:
            raise ValueError("Ambush requires at least one ally and two enemies")

        if min(self.edge_depth, self.forward_offset, self.side_offset, self.cluster_radius, self.min_distance) <= 0:
            raise ValueError("Position parameters must be positive")

    def _generate_cluster(self, count, center, occupied):
        positions = []

        for _ in range(count):
            for _ in range(1000):
                angle = self.rng.uniform(0, 2 * np.pi)
                distance = self.cluster_radius * np.sqrt(self.rng.random())

                position = center + distance * np.array([np.cos(angle), np.sin(angle)])

                if not (1 <= position[0] <= self.map_x - 1 and 1 <= position[1] <= self.map_y - 1):
                    continue

                if all(np.linalg.norm(position - other) >= self.min_distance for other in occupied):
                    positions.append(position)
                    occupied.append(position)
                    break
            else:
                raise RuntimeError("Could not generate valid ambush positions")

        return np.array(positions)

    def generate(self) -> Dict[str, Dict[str, Any]]:
        directions = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        inward = directions[self.rng.integers(0, len(directions))]
        sideways = np.array([-inward[1], inward[0]])

        half_size = np.dot(self.center, np.abs(inward))

        ally_center = self.center - inward * (half_size - self.edge_depth)
        enemy_center = ally_center + inward * self.forward_offset

        enemy_center_1 = enemy_center + sideways * self.side_offset
        enemy_center_2 = enemy_center - sideways * self.side_offset

        occupied = []

        ally_positions = self._generate_cluster(self.n_units, ally_center, occupied)

        first_group_size = self.n_enemies // 2

        enemy_group_1 = self._generate_cluster(first_group_size, enemy_center_1, occupied)
        enemy_group_2 = self._generate_cluster(self.n_enemies - first_group_size, enemy_center_2, occupied)

        enemy_positions = np.vstack((enemy_group_1, enemy_group_2))

        return {
            "ally_start_positions": {"item": ally_positions, "id": 0},
            "enemy_start_positions": {"item": enemy_positions, "id": 0},
        }

    @property
    def n_tasks(self):
        return inf


register_distribution("enemies_ambush_allies", EnemiesAmbushAlliesDistribution)

class AlliesSplitFormationDistribution(Distribution):
    def __init__(self, config):
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        self.map_size = np.array([config["map_x"], config["map_y"]])

        self.radius = config.get("cluster_radius", 3)
        self.spacing = config.get("cluster_spacing", 6)
        self.offset = config.get("team_offset", 9)
        self.min_distance = config.get("min_distance", 1.5)
        self.rng = default_rng(config.get("seed"))

        if min(self.n_units, self.n_enemies, self.radius, self.min_distance) <= 0 or self.spacing < 2 * self.radius:
            raise ValueError("Invalid formation parameters")

        if not self.radius + 1 <= self.offset <= min(self.map_size) / 2 - self.radius - 1:
            raise ValueError("Invalid team offset")

    def generate(self):
        rotate = self.rng.integers(2)
        w, h = self.map_size[::-1] if rotate else self.map_size
        r = self.radius

        # Posibilele centre ale clusterelor aliatilor
        centers = np.array([
            (x, y)
            for x in np.arange(r + 1, w / 2 - r, self.spacing)
            for y in np.arange(r + 1, h - r, self.spacing)
        ])

        if len(centers) < self.n_units:
            raise ValueError("Not enough space for allied clusters")

        # Numarul de clustere si distribuirea unitatilor
        k = self.rng.integers(1, self.n_units + 1)
        sizes = 1 + self.rng.multinomial(self.n_units - k, np.full(k, 1 / k))
        centers = centers[self.rng.choice(len(centers), k, replace=False)]

        # Adaugarea clusterului inamicilor
        centers = np.vstack((centers, [w / 2 + self.offset, h / 2]))
        sizes = np.append(sizes, self.n_enemies)

        # Generarea pozitiilor tuturor unitatilor
        positions = []

        for center, count in zip(centers, sizes):
            for _ in range(count):
                for _ in range(1000):
                    p = center + self.rng.uniform(-r, r, 2)

                    if np.linalg.norm(p - center) <= r and all(np.linalg.norm(p - q) >= self.min_distance for q in positions):
                        positions.append(p)
                        break
                else:
                    raise RuntimeError("Could not generate valid positions")

        positions = np.array(positions)

        # Schimbarea aleatorie a orientarii echipelor
        if self.rng.integers(2):
            positions[:, 0] = w - positions[:, 0]
        if rotate:
            positions = positions[:, ::-1]

        return {
            "ally_start_positions": {"item": positions[:self.n_units], "id": 0},
            "enemy_start_positions": {"item": positions[self.n_units:], "id": 0},
        }

    @property
    def n_tasks(self):
        return inf


register_distribution("allies_split_formation", AlliesSplitFormationDistribution)

class ChaosDistribution(Distribution):
    def __init__(self, config):
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        self.map_size = np.array([config["map_x"], config["map_y"]])

        self.min_distance = config.get("min_distance", 1.5)
        self.margin = config.get("margin", 1)
        self.rng = default_rng(config.get("seed"))

        if min(self.n_units, self.n_enemies, self.min_distance) <= 0 or self.margin < 0 or np.any(self.map_size <= 2 * self.margin):
            raise ValueError("Invalid chaos parameters")

    def generate(self):
        positions = []

        for _ in range(self.n_units + self.n_enemies):
            for _ in range(1000):
                p = self.rng.uniform(self.margin, self.map_size - self.margin)

                if all(np.linalg.norm(p - q) >= self.min_distance for q in positions):
                    positions.append(p)
                    break
            else:
                raise RuntimeError("Could not generate valid chaos positions")

        positions = np.array(positions)

        return {
            "ally_start_positions": {"item": positions[:self.n_units], "id": 0},
            "enemy_start_positions": {"item": positions[self.n_units:], "id": 0},
        }

    @property
    def n_tasks(self):
        return inf


register_distribution("chaos_distribution", ChaosDistribution)

class AsymmetricWeightedTeamsDistribution(Distribution):
    def __init__(self, config):
        self.units = np.array(config["unit_types"])
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]

        self.ally_weights = np.array(config["ally_weights"], dtype=float)
        self.enemy_weights = np.array(config["enemy_weights"], dtype=float)

        self.exceptions = set(config.get("exception_unit_types", []))
        self.env_key = config["env_key"]
        self.rng = default_rng(config.get("seed"))

        if min(self.n_units, self.n_enemies) < 1:
            raise ValueError("Both teams need at least one unit")

        for weights in (self.ally_weights, self.enemy_weights):
            if weights.shape != self.units.shape or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
                raise ValueError("Invalid unit weights")

            if not any(w > 0 and u not in self.exceptions for u, w in zip(self.units, weights)):
                raise ValueError("Invalid team composition")

    def _gen_team(self, count, weights):
        for _ in range(1000):
            team = self.rng.choice(self.units, size=count, p=weights / weights.sum()).tolist()

            if any(unit not in self.exceptions for unit in team):
                return team

        raise RuntimeError("Could not generate a valid team")

    def generate(self):
        return {
            self.env_key: {
                "ally_team": self._gen_team(self.n_units, self.ally_weights),
                "enemy_team": self._gen_team(self.n_enemies, self.enemy_weights),
                "id": 0,
            }
        }

    @property
    def n_tasks(self):
        return inf


register_distribution("asymmetric_weighted_teams", AsymmetricWeightedTeamsDistribution)

class MixtureDistribution(Distribution):

    def __init__(self, config):
        self.rng = default_rng(config.get("seed"))
        shared = {
            k: v for k, v in config.items() if k not in ("components", "dist_type")
        }
        self.distributions = []
        probs = []
        for component in config["components"]:
            component_config = deepcopy(shared)
            component_config.update(
                {k: v for k, v in component.items() if k != "prob"}
            )
            probs.append(component.get("prob", 1.0))
            distribution_cls = get_distribution(component_config["dist_type"])
            self.distributions.append(distribution_cls(component_config))
        probs = np.array(probs, dtype=float)
        if len(probs) == 0 or np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError("Invalid mixture probabilities")
        self.probs = probs / probs.sum()

    def generate(self) -> Dict[str, Dict[str, Any]]:
        index = self.rng.choice(len(self.distributions), p=self.probs)
        return self.distributions[index].generate()

    @property
    def n_tasks(self):
        return inf

register_distribution("mixture", MixtureDistribution)
 
class CappedWeightedTeamsDistribution(Distribution):
 
    def __init__(self, config):
        self.units = list(config["unit_types"])
        self.n_units = config["n_units"]
        self.n_enemies = config["n_enemies"]
        self.ally_weights = np.array(config["ally_weights"], dtype=float)
        self.enemy_weights = np.array(config["enemy_weights"], dtype=float)
        # tipuri care nu pot forma singure toata echipa
        self.exceptions = set(config.get("exception_unit_types", []))
        self.env_key = config["env_key"]
        self.rng = default_rng(config.get("seed"))
 
        max_counts = config.get("max_counts", {})
        unknown = set(max_counts) - set(self.units)
        if unknown:
            raise ValueError(f"max_counts has unknown unit types: {unknown}")
        self.max_counts = np.array(
            [max_counts.get(unit, inf) for unit in self.units], dtype=float
        )
 
        for count, weights in (
            (self.n_units, self.ally_weights),
            (self.n_enemies, self.enemy_weights),
        ):
            if (
                weights.shape != (len(self.units),)
                or np.any(weights < 0)
                or not np.isclose(weights.sum(), 1)
            ):
                raise ValueError("Invalid unit weights")
            if self.max_counts[weights > 0].sum() < count:
                raise ValueError("max_counts is too small to fill the team")
            if not any(
                w > 0 and m > 0 and u not in self.exceptions
                for u, w, m in zip(self.units, weights, self.max_counts)
            ):
                raise ValueError("Invalid team composition")
 
    def _gen_team(self, count, weights):
        for _ in range(1000):
            counts = np.zeros(len(self.units))
            team = []
            for _ in range(count):
                available = np.where(counts < self.max_counts, weights, 0)
                index = self.rng.choice(
                    len(self.units), p=available / available.sum()
                )
                counts[index] += 1
                team.append(self.units[index])
 
            if any(unit not in self.exceptions for unit in team):
                return team
 
        raise RuntimeError("Could not generate a valid team")
 
    def generate(self) -> Dict[str, Dict[str, Any]]:
        return {
            self.env_key: {
                "ally_team": self._gen_team(self.n_units, self.ally_weights),
                "enemy_team": self._gen_team(
                    self.n_enemies, self.enemy_weights
                ),
                "id": 0,
            }
        }
 
    @property
    def n_tasks(self):
        return inf
 
register_distribution("capped_weighted_teams", CappedWeightedTeamsDistribution)
 