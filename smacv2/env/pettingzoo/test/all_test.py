import functools
import os
import pickle

# render_test also opens a "human" window, so run SDL headless
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest  # noqa: E402
from pettingzoo import test  # noqa: E402

from smacv2.env.pettingzoo import StarCraft2PZEnv as sc2  # noqa: E402


def capability_config(unit_types, weights, exception_unit_types=()):
    return {
        "n_units": 5,
        "n_enemies": 5,
        "team_gen": {
            "dist_type": "weighted_teams",
            "unit_types": unit_types,
            "weights": weights,
            "exception_unit_types": list(exception_unit_types),
            "observe": True,
        },
        "start_positions": {
            "dist_type": "surrounded_and_reflect",
            "p": 0.5,
            "map_x": 32,
            "map_y": 32,
        },
    }


protoss = (["stalker", "zealot", "colossus"], [0.45, 0.45, 0.1])
terran = (["marine", "marauder", "medivac"], [0.45, 0.45, 0.1], ["medivac"])
zerg = (["zergling", "baneling", "hydralisk"], [0.45, 0.1, 0.45], ["baneling"])
env_args = [
    pytest.param(
        {
            "map_name": f"10gen_{race}",
            "capability_config": capability_config(*units),
            **options,
        },
        id=f"10gen_{race}{suffix}",
    )
    for race, units in [
        ("protoss", protoss),
        ("terran", terran),
        ("zerg", zerg),
    ]
    for suffix, options in [
        ("", {}),
        # conic field of view and extended partial observability
        ("_conic_epo", {"conic_fov": True, "prob_obs_enemy": 0.0}),
    ]
]


@pytest.mark.parametrize("kwargs", env_args)
def test_env(kwargs):
    env = sc2.env(**kwargs)
    test.api_test(env)
    env.close()

    recreated_env = pickle.loads(pickle.dumps(env))
    test.api_test(recreated_env)
    recreated_env.close()


@pytest.mark.parametrize("kwargs", env_args)
def test_parallel_env(kwargs):
    env = sc2.parallel_env(**kwargs)
    test.parallel_api_test(env)
    env.close()


@pytest.mark.parametrize("kwargs", env_args)
def test_state(kwargs):
    # test.state_test samples actions without the action mask, which SMAC
    # rejects
    env = sc2.parallel_env(**kwargs)
    observations, _ = env.reset(seed=0)
    assert env.state_space.contains(env.state())
    while env.agents:
        actions = {
            agent: env.action_space(agent).sample(
                observations[agent]["action_mask"]
            )
            for agent in env.agents
        }
        observations, *_ = env.step(actions)
        assert env.state_space.contains(env.state())
    env.close()


@pytest.mark.parametrize("kwargs", env_args)
def test_render(kwargs):
    test.render_test(functools.partial(sc2.env, **kwargs))
