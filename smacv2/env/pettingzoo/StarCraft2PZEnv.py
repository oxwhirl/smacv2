"""PettingZoo wrapper for SMACv2.

Takes the arguments of StarCraft2Env. SMACv2 scenarios are created by passing
a ``capability_config``, as with StarCraftCapabilityEnvWrapper, e.g.
``parallel_env(map_name="10gen_protoss", capability_config={...})``.
"""

import gymnasium
import numpy as np
from gymnasium import spaces
from gymnasium.utils import EzPickle
from pettingzoo.utils import wrappers
from pettingzoo.utils.conversions import parallel_to_aec_wrapper
from pettingzoo.utils.env import ParallelEnv

from smacv2.env import StarCraft2Env, StarCraftCapabilityEnvWrapper

max_cycles_default = 1000


def parallel_env(max_cycles=max_cycles_default, render_mode=None, **smac_args):
    return _parallel_env(max_cycles, render_mode, **smac_args)


def raw_env(max_cycles=max_cycles_default, render_mode=None, **smac_args):
    return parallel_to_aec_wrapper(
        parallel_env(max_cycles, render_mode, **smac_args)
    )


def make_env(raw_env):
    def env_fn(**kwargs):
        env = raw_env(**kwargs)
        env = wrappers.AssertOutOfBoundsWrapper(env)
        env = wrappers.OrderEnforcingWrapper(env)
        return env

    return env_fn


class smac_parallel_env(ParallelEnv):
    def __init__(self, env, max_cycles, render_mode=None):
        self.env = env
        # the StarCraft2Env, also when wrapped for SMACv2's capabilities
        self._sc2 = (
            env.env if isinstance(env, StarCraftCapabilityEnvWrapper) else env
        )
        self.max_cycles = max_cycles
        self.render_mode = render_mode

        # SMACv2 draws new unit types every episode, so agents are not
        # named after them
        self.possible_agents = [
            f"agent_{i}" for i in range(self._sc2.n_agents)
        ]
        self.agents = []
        self._agent_ids = {
            agent: i for i, agent in enumerate(self.possible_agents)
        }

        # action 0 (no-op) is only for dead agents, which leave self.agents
        n_actions = self._sc2.get_total_actions() - 1
        observation_space = spaces.Dict(
            {
                "observation": spaces.Box(
                    low=-1,
                    high=1,
                    shape=(self._sc2.get_obs_size(),),
                    dtype=np.float32,
                ),
                "action_mask": spaces.Box(
                    low=0, high=1, shape=(n_actions,), dtype=np.int8
                ),
            }
        )
        self.observation_spaces = {
            agent: observation_space for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: spaces.Discrete(n_actions) for agent in self.possible_agents
        }
        self.state_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._sc2.get_state_size(),),
            dtype=np.float32,
        )
        self._cycles = 0

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn(
                "You are calling render method without specifying any "
                "render mode."
            )
            return None
        return self.env.render(mode=self.render_mode)

    def close(self):
        self.env.close()

    def reset(self, seed=None, options=None):
        if seed is not None:
            # StarCraft II is seeded when it is launched
            self._sc2._seed = seed
            if self._sc2._sc2_proc is not None:
                self._sc2.full_restart()
        self.env.reset()
        # SMAC launches StarCraft II on reset until an episode has ended;
        # resetting earlier (e.g. after max_cycles) only needs a restart
        self._sc2._episode_count = max(self._sc2._episode_count, 1)

        self.agents = self.possible_agents[:]
        self._cycles = 0
        return self._observe_all(), {agent: {} for agent in self.agents}

    def get_agent_smac_id(self, agent):
        return self._agent_ids[agent]

    def _observe_all(self):
        obs = self.env.get_obs()
        observations = {}
        for agent in self.agents:
            agent_id = self._agent_ids[agent]
            action_mask = self.env.get_avail_agent_actions(agent_id)[1:]
            observations[agent] = {
                "observation": np.asarray(obs[agent_id], dtype=np.float32),
                "action_mask": np.asarray(action_mask, dtype=np.int8),
            }
        return observations

    def _is_dead(self, agent):
        return self._sc2.get_unit_by_id(self._agent_ids[agent]).health == 0

    def step(self, actions):
        # SMAC's actions are shifted by one, as action 0 is the no-op
        smac_actions = [0] * self._sc2.n_agents
        for agent in self.agents:
            smac_actions[self._agent_ids[agent]] = int(actions[agent]) + 1

        timeouts = self._sc2.timeouts
        reward, terminated, info = self.env.step(smac_actions)
        self._cycles += 1
        # SMAC also ends episodes at its time limit, which is a truncation
        timed_out = self._sc2.timeouts > timeouts
        terminated = terminated and not timed_out
        truncated = not terminated and (
            timed_out or self._cycles >= self.max_cycles
        )

        observations = self._observe_all()
        rewards = {agent: reward for agent in self.agents}
        terminations = {
            agent: terminated or self._is_dead(agent) for agent in self.agents
        }
        truncations = {agent: truncated for agent in self.agents}
        infos = {agent: dict(info) for agent in self.agents}
        self.agents = [
            agent
            for agent in self.agents
            if not (terminations[agent] or truncations[agent])
        ]
        return observations, rewards, terminations, truncations, infos

    def state(self):
        return np.asarray(self.env.get_state(), dtype=np.float32)


env = make_env(raw_env)


class _parallel_env(smac_parallel_env, EzPickle):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "sc2"}

    def __init__(self, max_cycles, render_mode=None, **smac_args):
        EzPickle.__init__(self, max_cycles, render_mode, **smac_args)
        if "capability_config" in smac_args:
            env = StarCraftCapabilityEnvWrapper(**smac_args)
        else:
            env = StarCraft2Env(**smac_args)
        super().__init__(env, max_cycles, render_mode)
